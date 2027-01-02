"""统一训练流程：逐日计算损失、梯度累积、验证早停、样本外预测。"""
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from CalcAlpha.Models.dataloader import PanelLoader, SharedBlocks
from CalcAlpha.Models.losses import loss_fn


# 一、基础设置：随机种子、设备和优化器
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for(cfg):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(device if cfg.device == 'auto' else cfg.device)


def build_optimizer(model, cfg):
    optimizers = {'adamw': torch.optim.AdamW, 'adam': torch.optim.Adam, 'sgd': torch.optim.SGD}
    return optimizers[cfg.optimizer](model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def build_scheduler(optimizer, cfg):
    if cfg.scheduler is None:
        return None
    schedulers = {'plateau': torch.optim.lr_scheduler.ReduceLROnPlateau}
    return schedulers[cfg.scheduler](optimizer, mode='min', **cfg.scheduler_params)


# 二、前向与损失：特征由模型内部处理，标签保留在 CPU
def forward(model, x, cfg, device):
    with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == 'cuda',
                        dtype=torch.float16):
        return model(x)


def prediction(output):
    return output['pred'] if isinstance(output, dict) else output


def batch_loss(model, batch, cfg, device, generator=None):
    x, target = batch['x'], batch['y']
    warmup = x.get('_warmup', False)
    minimum = 1 if cfg.loss == 'model' else 2
    if warmup or target.numel() < minimum:
        # 预热日或股票不足时，递推模型仍要更新状态，但不建立梯度图。
        if warmup or '_reset_stream' in x:
            with torch.no_grad():
                forward(model, dict(x, _warmup=True), cfg, device)
        return None

    output = forward(model, x, cfg, device)
    # 损失在 autocast 外计算；loss_fn 统一处理标签中的缺失值。
    if cfg.loss == 'model':
        loss = model.compute_loss(output, target, generator=generator, **cfg.loss_params)
    else:
        loss = loss_fn(prediction(output), target, cfg.loss, cfg.loss_params, generator)
    # NaN 必须在发生当天停止，避免继续更新权重后整轮失效。
    if loss is not None and not torch.isfinite(loss).item():
        raise FloatingPointError(f"date_idx={batch['date_idx']} 损失非有限")
    return loss


def mean_loss(losses):
    if not losses:
        raise ValueError('本阶段没有有效损失，请检查标签和股票池')
    return torch.stack(losses).mean().item()


# 三、进度显示：历史预热和目标日期分别计数
def phase_batches(loader, label):
    start = last = perf_counter()
    counts = {'warmup': 0, 'target': 0}
    warm_days = int(loader.indices[0]) if getattr(loader.data, 'sequential', False) else 0
    print(f'[{label}] loading; warmup_days={warm_days} target_days={len(loader)}', flush=True)
    for batch in loader:
        yield batch
        phase = 'warmup' if batch['x'].get('_warmup', False) else 'target'
        counts[phase] += 1
        count = counts[phase]
        total = warm_days if phase == 'warmup' else len(loader)
        now = perf_counter()
        if count == 1 or count == total or count % 250 == 0 or now-last >= 30:
            day = loader.data.dates[batch['date_idx']]
            print(f'[{label}] {phase} {count}/{total} date={day} elapsed={now-start:.1f}s', flush=True)
            last = now


# 四、单轮训练与验证：每日截面等权，按有效训练日累积梯度
def train_epoch(model, loader, optimizer, scaler, cfg, device, progress_label=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses, pending = [], 0
    begin = getattr(model, 'begin_accumulation', None)
    backward = getattr(model, 'backward_accumulation', None)
    if begin is not None:
        begin()

    def update(count):
        # 具有共享中间编码的模型，在 unscale 和裁剪之前补齐编码器梯度。
        if backward is not None:
            backward()
        scaler.unscale_(optimizer)
        # 最后不足 accum 天时，将梯度恢复为实际有效天数的平均值。
        if count != cfg.accum:
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(cfg.accum/count)
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if begin is not None:
            begin()

    label = progress_label or f'{cfg.models} {device} train'
    for batch in phase_batches(loader, label):
        loss = batch_loss(model, batch, cfg, device)
        if loss is None:
            continue
        scaler.scale(loss/cfg.accum).backward()
        losses.append(loss.detach())
        pending += 1
        if pending == cfg.accum:
            update(pending)
            pending = 0
    if pending:
        update(pending)
    return mean_loss(losses)


@torch.no_grad()
def valid_loss(model, loader, cfg, device):
    model.eval()
    losses = []
    generator = torch.Generator()
    for batch in phase_batches(loader, f'{cfg.models} {device} valid'):
        # 每日随机采样固定，保证不同 epoch 的验证结果可以比较。
        generator.manual_seed(cfg.seed + batch['date_idx'])
        loss = batch_loss(model, batch, cfg, device, generator)
        if loss is not None:
            losses.append(loss)
    return mean_loss(losses)


# 五、共享读数：CPU 只准备一份数据，各模型在自己的设备上消费
def shared_phase(states, data, indices, cfg, phase, epoch, window='1/1'):
    host_device = next((state['device'] for state in states if state['device'].type == 'cuda'),
                       torch.device('cpu'))
    source_cfg = replace(cfg, seed=cfg.seed + epoch - 1)
    reader = PanelLoader(data, indices, source_cfg, host_device, shuffle=phase == 'train')

    def work(index, state, shared):
        device, model, model_cfg = state['device'], state['model'], state['cfg']
        scope = torch.cuda.device(device) if device.type == 'cuda' else nullcontext()
        with scope:
            loader = PanelLoader(state['data'], indices, model_cfg, device,
                                 host_blocks=shared.consume(index))
            if phase == 'train':
                label = f"window={window} {state['name']} {device} epoch={epoch}"
                return train_epoch(model, loader, state['optimizer'], state['scaler'],
                                   model_cfg, device, progress_label=label)
            if phase == 'valid':
                return valid_loss(model, loader, model_cfg, device)
            return predict(model, loader, model_cfg, device)

    with SharedBlocks(reader, len(states)) as shared, ThreadPoolExecutor(max_workers=len(states)) as executor:
        futures = {executor.submit(work, i, state, shared): state['name']
                   for i, state in enumerate(states)}
        results = {}
        try:
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        except BaseException as error:
            # 任一任务失败就通知其他消费者退出，防止共享队列互相等待。
            shared.error = shared.error or error
            shared.cancel.set()
            raise
    print(f'shared window={window} phase={phase} epoch={epoch} '
          f'models={len(states)} CPU_blocks_read={shared.read_count}', flush=True)
    return results


# 六、窗口训练：独立优化器、验证选模、早停，最后统一预测测试集
def record_epoch(state, epoch, train, valid):
    cfg, optimizer = state['cfg'], state['optimizer']
    lr = optimizer.param_groups[0]['lr']
    if state['scheduler'] is not None:
        state['scheduler'].step(valid)
    state['log'].append(dict(epoch=epoch, train_loss=train, valid_loss=valid,
                             lr=lr, next_lr=optimizer.param_groups[0]['lr']))
    pd.DataFrame(state['log']).to_csv(state['out'] / 'train_log.csv', index=False)
    if valid < state['best']:
        state['best'], state['best_epoch'] = valid, epoch
        torch.save(state['model'].state_dict(), state['out'] / 'best_model.pt')
    state['stopped'] = epoch - state['best_epoch'] >= cfg.patience


def run_shared_window(states, data, splits, cfg, window='1/1'):
    # 1. 每个窗口重建优化器；模型权重由 main 负责继承。
    for state in states:
        model, device, model_cfg = state['model'], state['device'], state['cfg']
        state['out'].mkdir(parents=True, exist_ok=True)
        model.to(device)
        optimizer = build_optimizer(model, model_cfg)
        state.update(optimizer=optimizer, scheduler=build_scheduler(optimizer, model_cfg),
                     scaler=torch.amp.GradScaler('cuda', enabled=model_cfg.amp and device.type == 'cuda'),
                     best=float('inf'), best_epoch=0, log=[], stopped=False)
        del optimizer

    # 2. 所有活跃模型依次完成训练和验证；各自保存最佳权重并判断早停。
    for epoch in range(1, cfg.epochs + 1):
        active = [state for state in states if not state['stopped']]
        if not active:
            break
        train = shared_phase(active, data, splits[0], cfg, 'train', epoch, window)
        valid = shared_phase(active, data, splits[1], cfg, 'valid', epoch, window)
        for state in active:
            name = state['name']
            record_epoch(state, epoch, train[name], valid[name])
            print(f'window={window} {name} epoch={epoch} '
                  f'train={train[name]:.6f} valid={valid[name]:.6f}', flush=True)

    # 3. 恢复最佳权重并释放优化器，再计算各自的样本外预测。
    for state in states:
        weights = torch.load(state['out'] / 'best_model.pt', map_location=state['device'], weights_only=True)
        state['model'].load_state_dict(weights)
        del weights
        for key in ('optimizer', 'scheduler', 'scaler'):
            del state[key]
    predictions = shared_phase(states, data, splits[2], cfg, 'test', 1, window)
    return {state['name']: (dict(best_epoch=state['best_epoch'], valid_loss_best=state['best']),
                            predictions[state['name']]) for state in states}


# 七、预测与输出：按股票索引写回，未参与预测的股票保持 NaN
@torch.no_grad()
def predict(model, loader, cfg, device):
    model.eval()
    dates, alpha = [], []
    for batch in phase_batches(loader, f'{cfg.models} {device} predict'):
        x = batch['x']
        if x.get('_warmup', False):
            forward(model, x, cfg, device)
            continue
        ids = batch['ids'].numpy()
        row = np.full(len(loader.data.ticks), np.nan, np.float32)
        if len(ids):
            row[ids] = prediction(forward(model, x, cfg, device)).float().cpu().numpy()
        elif '_reset_stream' in x:
            forward(model, dict(x, _warmup=True), cfg, device)
        dates.append(batch['date_idx'])
        alpha.append(row)
    return np.array(dates), np.stack(alpha)


def write_config(out, cfg, name, data):
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(asdict(cfg), model_name=name, prepared_metadata=data.meta,
                    windows=data.windows, mask_windows=data.mask_windows)
    (out / 'config.json').write_text(json.dumps(settings, default=str, ensure_ascii=False, indent=2),
                                      encoding='utf-8')


def save_results(out, data, predictions, model, extra=None, *, factor_name=None):
    indices = np.concatenate([days for days, _ in predictions])
    alpha = np.concatenate([values for _, values in predictions])
    np.save(out / 'alpha.npy', alpha)
    np.save(out / 'alpha_dates.npy', data.dates[indices])
    np.save(out / 'alpha_ticks.npy', data.ticks)
    if factor_name is not None:
        from CalcAlpha.baseline.data_utils import save_factor
        path = save_factor(factor_name, data.dates[indices], data.ticks, alpha)
        print(f'factor_pool: {path}', flush=True)
    result = dict(parameters=sum(parameter.numel() for parameter in model.parameters()),
                  predicted_days=len(indices), **(extra or {}))
    pd.DataFrame([result]).to_csv(out / 'metrics.csv', index=False)
    print(result, flush=True)
    return result
