"""统一训练、最小验证损失选模、样本外预测及输出。
main / main_rolling
    │
    └── run_window()
          ├── 构建 Train / Valid / Test Loader
          │
          ├── fit()
          │     ├── 初始化 Optimizer、Scheduler、GradScaler
          │     │
          │     ├── 循环 Epoch
          │     │     ├── train_epoch()
          │     │     │     ├── Forward
          │     │     │     ├── Loss
          │     │     │     ├── Backward
          │     │     │     └── 梯度累积及参数更新
          │     │     │
          │     │     ├── valid_loss()
          │     │     ├── Scheduler.step(Valid Loss)
          │     │     ├── 保存最小 Valid Loss 权重
          │     │     └── Early Stopping
          │     │
          │     └── 恢复最佳模型权重
          │
          └── predict()
                └── 输出 Test Alpha
"""
import json
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from CalcAlpha.Models.dataloader import PanelLoader
from CalcAlpha.Models.losses import loss_fn


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for(cfg):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg.device == 'auto' else cfg.device)


def mean_loss(losses):
    if not losses:
        raise ValueError('没有有效损失，请检查标签与股票池')
    value = torch.stack(losses).mean().item()
    if not np.isfinite(value):
        raise FloatingPointError('损失非有限')
    return value


def forward(model, x, cfg, device):
    with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == 'cuda', dtype=torch.float16):
        return model(x)


def prediction(output):
    return output['pred'] if isinstance(output, dict) else output


def phase_batches(loader, label):
    """Report history replay separately from target batches, including IO waits."""
    start = last = perf_counter()
    warm = count = 0
    total_warm = int(loader.indices[0]) if getattr(loader.data, 'sequential', False) else 0
    print(f'[{label}] loading; warmup_days={total_warm} target_days={len(loader)}', flush=True)
    for batch in loader:
        yield batch
        now = perf_counter()
        is_warm = batch['x'].get('_warmup', False)
        if is_warm:
            warm += 1
            if warm == 1 or warm == total_warm or now-last >= 30:
                day = loader.data.dates[batch['date_idx']]
                print(f'[{label}] warmup {warm}/{total_warm} date={day} elapsed={now-start:.1f}s', flush=True)
                last = now
        else:
            count += 1
            if count == 1 or count == len(loader) or count % 250 == 0 or now-last >= 30:
                day = loader.data.dates[batch['date_idx']]
                print(f'[{label}] target {count}/{len(loader)} date={day} elapsed={now-start:.1f}s', flush=True)
                last = now


def batch_loss(model, batch, cfg, device, generator=None):
    """前向仅一次；模型可返回预测张量，或含 pred 及中间结果的字典。"""
    if batch['x'].get('_warmup', False):
        with torch.no_grad():
            forward(model, batch['x'], cfg, device)
        return None
    target = batch['y']
    if target.numel() == 0 or (cfg.loss != 'model' and target.numel() < 2):
        if '_reset_stream' in batch['x']:
            with torch.no_grad():
                forward(model, dict(batch['x'], _warmup=True), cfg, device)
        return None
    output = forward(model, batch['x'], cfg, device)
    # Loss 在 autocast 外计算；自定义损失负责 FP32、标签对齐与有效性判断。
    if cfg.loss == 'model':
        return model.compute_loss(output, target, generator=generator, **cfg.loss_params)
    loss = loss_fn(prediction(output), target, cfg.loss, cfg.loss_params, generator)
    if loss is not None and not torch.isfinite(loss).item():
        pred = prediction(output)
        bad_inputs = [k for k,v in batch['x'].items()
                      if isinstance(v, torch.Tensor) and v.is_floating_point()
                      and not torch.isfinite(v).all().item()]
        raise FloatingPointError(
            f"Nonfinite loss at date_idx={batch['date_idx']}; "
            f"nonfinite_predictions={(~torch.isfinite(pred)).sum().item()}; "
            f"nonfinite_inputs={bad_inputs}")
    return loss


def train_epoch(model, loader, optimizer, scaler, cfg, device, progress_label=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses, pending = [], 0

    def step(n):
        scaler.unscale_(optimizer)
        # 尾部不足 accum 天时，恢复实际有效天数的平均梯度。
        if n != cfg.accum:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(cfg.accum/n)
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    label = progress_label or f'{cfg.models} {device} train'
    for b in phase_batches(loader, label):
        if b['x'].get('_warmup', False):
            batch_loss(model, b, cfg, device)
            continue
        loss = batch_loss(model, b, cfg, device)
        if loss is not None:
            scaler.scale(loss/cfg.accum).backward()
            losses.append(loss.detach())
            pending += 1
            if pending == cfg.accum:
                step(pending)
                pending = 0
    if pending:
        step(pending)
    return mean_loss(losses)


@torch.no_grad()
def valid_loss(model, loader, cfg, device):
    model.eval()
    losses = []
    generator = torch.Generator()
    for b in phase_batches(loader, f'{cfg.models} {device} valid'):
        # 固定每日随机采样，验证损失可跨 epoch 比较。
        generator.manual_seed(cfg.seed + b['date_idx'])
        loss = batch_loss(model, b, cfg, device, generator)
        if loss is not None:
            losses.append(loss)
    return mean_loss(losses)


def build_optimizer(model, cfg):
    """统一构建优化器，学习率及权重衰减由 Config 控制。"""
    optimizers = {
        'adamw': torch.optim.AdamW, 
        'adam': torch.optim.Adam,
        'sgd': torch.optim.SGD}
    return optimizers[cfg.optimizer](model.parameters(), lr=cfg.lr,
                                     weight_decay=cfg.weight_decay)


def build_scheduler(optimizer, cfg):
    """验证损失进入平台期时降低学习率；None 保留固定学习率。"""
    if cfg.scheduler is None:
        return None
    if cfg.scheduler != 'plateau':
        raise ValueError(f'未知学习率调度器: {cfg.scheduler}')
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', **cfg.scheduler_params)


def fit(model, loaders, cfg, out, device):
    """每个窗口新建优化器与调度器，网络继承上一窗口最优权重。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp and device.type == 'cuda')
    best, best_epoch, log = float('inf'), 0, []
    path = out / 'best_model.pt'
    for epoch in range(1, cfg.epochs+1):
        lr = optimizer.param_groups[0]['lr']
        tr = train_epoch(model, loaders[0], optimizer, scaler, cfg, device)
        va = valid_loss(model, loaders[1], cfg, device)
        if scheduler is not None:
            scheduler.step(va)
        next_lr = optimizer.param_groups[0]['lr']
        log.append(dict(epoch=epoch, train_loss=tr, valid_loss=va,
                        lr=lr, next_lr=next_lr))
        pd.DataFrame(log).to_csv(out/'train_log.csv', index=False)
        print(f'epoch={epoch:03d} train_loss={tr:.6f} valid_loss={va:.6f} '
              f'lr={lr:.2e} next_lr={next_lr:.2e}', flush=True)
        if va < best:
            best, best_epoch = va, epoch
            torch.save(model.state_dict(), path)
        if epoch-best_epoch >= cfg.patience:
            print(f'early stopping: best_epoch={best_epoch}', flush=True)
            break
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return dict(best_epoch=best_epoch, valid_loss_best=best)


@torch.no_grad()
def predict(model, loader, cfg, device):
    """仅预测 Alpha，不使用未来标签，不计算评价指标。"""
    model.eval()
    dates, alpha = [], []
    for b in phase_batches(loader, f'{cfg.models} {device} predict'):
        if b['x'].get('_warmup', False):
            forward(model, b['x'], cfg, device)
            continue
        ids, t = b['ids'].numpy(), b['date_idx']
        a = np.full(len(loader.data.ticks), np.nan, np.float32)
        if len(ids):
            a[ids] = prediction(forward(model, b['x'], cfg, device)).float().cpu().numpy()
        elif '_reset_stream' in b['x']:
            forward(model, dict(b['x'], _warmup=True), cfg, device)
        dates.append(t)
        alpha.append(a)
    return np.array(dates), np.stack(alpha)


def run_window(model, data, splits, cfg, out, device):
    if hasattr(model, 'fit_window'):
        return model.fit_window(data, splits, cfg, out)
    loaders = [PanelLoader(data, ix, cfg, device, shuffle=i == 0) for i, ix in enumerate(splits)]
    best = fit(model, loaders, cfg, out, device)
    return best, predict(model, loaders[2], cfg, device)


def write_config(out, cfg, name, data):
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(asdict(cfg), model_name=name, prepared_metadata=data.meta,
                    windows=data.windows, mask_windows=data.mask_windows)
    (out/'config.json').write_text(json.dumps(settings, default=str, ensure_ascii=False, indent=2), encoding='utf-8')


def save_results(out, data, predictions, model, extra=None, *, factor_name=None):
    """拼接无重叠样本外预测，保留训练摘要；收益及 IC 交给 backtest。"""
    ix = np.concatenate([p[0] for p in predictions])
    if np.any(np.diff(ix) != 1):
        raise ValueError('测试日期有重复或断档')
    alpha = np.concatenate([p[1] for p in predictions])
    np.save(out/'alpha.npy', alpha)
    np.save(out/'alpha_dates.npy', data.dates[ix])
    np.save(out/'alpha_ticks.npy', data.ticks)
    if factor_name is not None:
        from CalcAlpha.baseline.data_utils import save_factor
        path = save_factor(factor_name, data.dates[ix], data.ticks, alpha)
        print(f'factor_pool: {path}', flush=True)
    result = dict(parameters=sum(p.numel() for p in model.parameters()) if isinstance(model, nn.Module) else None,
                  predicted_days=len(ix))
    result.update(extra or {})
    pd.DataFrame([result]).to_csv(out/'metrics.csv', index=False)
    print(result, flush=True)
    return result


def shared_phase(states, data, indices, cfg, phase, epoch, window='1/1'):
    """Run one synchronized phase; all models consume one shared CPU block stream."""
    import contextlib
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from dataclasses import replace
    from CalcAlpha.Models.dataloader import SharedBlocks

    cuda = next((s['device'] for s in states if s['device'].type == 'cuda'), torch.device('cpu'))
    source_cfg = replace(cfg, seed=cfg.seed + epoch - 1)
    # If GPU caching is off, every consumer receives single-day blocks.
    reader = PanelLoader(data, indices, source_cfg, cuda, shuffle=phase == 'train')
    if cuda.type == 'cpu':
        reader.cache = False

    def work(index, state, shared):
        device = state['device']
        scope = torch.cuda.device(device) if device.type == 'cuda' else contextlib.nullcontext()
        try:
            with scope:
                loader = PanelLoader(state['data'], indices, state['cfg'], device,
                                     host_blocks=shared.consume(index))
                if phase == 'train':
                    return train_epoch(state['model'], loader, state['optimizer'], state['scaler'], state['cfg'], device,
                                       progress_label=f"window={window} {state['name']} {device} epoch={epoch}")
                if phase == 'valid':
                    return valid_loss(state['model'], loader, state['cfg'], device)
                return predict(state['model'], loader, state['cfg'], device)
        except BaseException as exc:
            if shared.error is None:
                shared.error = exc
            print(f"task failed: model={state['name']} device={device}: {exc}", flush=True)
            shared.cancel.set()
            raise

    with SharedBlocks(reader, len(states)) as shared:
        with ThreadPoolExecutor(max_workers=len(states)) as executor:
            futures = {executor.submit(work, i, state, shared): state['name'] for i, state in enumerate(states)}
            results = {}
            try:
                for future in as_completed(futures):
                    results[futures[future]] = future.result()
            except BaseException:
                shared.cancel.set()
                raise
    print(f'shared window={window} phase={phase} epoch={epoch} models={len(states)} CPU_blocks_read={shared.read_count}', flush=True)
    return results


def run_shared_window(states, data, splits, cfg, window='1/1'):
    """Independent optimizers/checkpoints/early stopping, synchronized data phases."""
    for state in states:
        c, model, device = state['cfg'], state['model'], state['device']
        state['out'].mkdir(parents=True, exist_ok=True)
        model.to(device)
        optimizer = build_optimizer(model, c)
        state.update(optimizer=optimizer, scheduler=build_scheduler(optimizer, c),
                     scaler=torch.amp.GradScaler('cuda', enabled=c.amp and device.type == 'cuda'),
                     best=float('inf'), best_epoch=0, log=[], stopped=False)
    for epoch in range(1, cfg.epochs + 1):
        active = [s for s in states if not s['stopped']]
        if not active:
            break
        rates = {s['name']: s['optimizer'].param_groups[0]['lr'] for s in active}
        train = shared_phase(active, data, splits[0], cfg, 'train', epoch, window)
        valid = shared_phase(active, data, splits[1], cfg, 'valid', epoch, window)
        for state in active:
            name, c = state['name'], state['cfg']
            if state['scheduler'] is not None:
                state['scheduler'].step(valid[name])
            state['log'].append(dict(epoch=epoch, train_loss=train[name], valid_loss=valid[name],
                                     lr=rates[name], next_lr=state['optimizer'].param_groups[0]['lr']))
            pd.DataFrame(state['log']).to_csv(state['out'] / 'train_log.csv', index=False)
            print(f'window={window} {name} epoch={epoch} train={train[name]:.6f} valid={valid[name]:.6f}', flush=True)
            if valid[name] < state['best']:
                state['best'], state['best_epoch'] = valid[name], epoch
                torch.save(state['model'].state_dict(), state['out'] / 'best_model.pt')
            state['stopped'] = epoch - state['best_epoch'] >= c.patience
    for state in states:
        state['model'].load_state_dict(torch.load(state['out'] / 'best_model.pt',
                                                map_location=state['device'], weights_only=True))
        # Training state is not needed during prediction or the next window.
        for key in ('optimizer', 'scheduler', 'scaler'):
            del state[key]
    predictions = shared_phase(states, data, splits[2], cfg, 'test', 1, window)
    return {s['name']: (dict(best_epoch=s['best_epoch'], valid_loss_best=s['best']), predictions[s['name']])
            for s in states}
