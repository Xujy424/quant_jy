"""与模型解耦的训练、最小验证损失选模、预测和统一结果输出。"""
import json
import random
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from dataset import PanelLoader
from losses import loss_fn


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


def train_epoch(model, loader, optimizer, scaler, cfg, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses, pending = [], 0

    def step(n):
        scaler.unscale_(optimizer)
        if n != cfg.accum:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(cfg.accum/n)
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    for i, b in enumerate(loader, 1):
        if b['y'].numel() >= 2:
            pred = forward(model, b['x'], cfg, device)
            loss = loss_fn(pred, b['y'], cfg)
            if loss is not None:
                scaler.scale(loss/cfg.accum).backward()
                losses.append(loss.detach())
                pending += 1
                if pending == cfg.accum:
                    step(pending)
                    pending = 0
        if i == 1 or i % 100 == 0 or i == len(loader):
            print(f'train {i}/{len(loader)}', flush=True)
    if pending:
        step(pending)
    return mean_loss(losses)


@torch.inference_mode()
def valid_loss(model, loader, cfg, device):
    model.eval()
    losses = []
    generator = torch.Generator() if cfg.loss == 'pairwise' else None
    for b in loader:
        if b['y'].numel() < 2:
            continue
        # Pairwise 验证固定每日采样对，避免随机采样改变最优epoch。
        if generator is not None:
            generator.manual_seed(cfg.seed + b['date_idx'])
        loss = loss_fn(forward(model, b['x'], cfg, device), b['y'], cfg, generator)
        if loss is not None:
            losses.append(loss)
    return mean_loss(losses)


def fit(model, loaders, cfg, out, device):
    """每次fit新建优化器；model可带入上一窗口最优权重。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp and device.type == 'cuda')
    best, best_epoch, log = float('inf'), 0, []
    path = out / 'best_model.pt'
    for epoch in range(1, cfg.epochs+1):
        tr = train_epoch(model, loaders[0], optimizer, scaler, cfg, device)
        va = valid_loss(model, loaders[1], cfg, device)
        log.append(dict(epoch=epoch, train_loss=tr, valid_loss=va))
        pd.DataFrame(log).to_csv(out/'train_log.csv', index=False)
        print(f'epoch={epoch:03d} train_loss={tr:.6f} valid_loss={va:.6f}', flush=True)
        if va < best:
            best, best_epoch = va, epoch
            torch.save(model.state_dict(), path)
        if epoch-best_epoch >= cfg.patience:
            print(f'early stopping: best_epoch={best_epoch}', flush=True)
            break
    # 此权重用于当期test，同时也是下一窗口唯一 warm-start 来源。
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return dict(best_epoch=best_epoch, valid_loss_best=best)


def correlations(pred, y):
    m = np.isfinite(pred) & np.isfinite(y)
    a, b = pred[m], y[m]
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan, np.nan
    return np.corrcoef(a, b)[0, 1], np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]


@torch.inference_mode()
def predict(model, loader, cfg, device):
    model.eval()
    dates, alpha, rows, gates = [], [], [], []
    data = loader.data
    for b in loader:
        ids, t = b['ids'].numpy(), b['date_idx']
        p = forward(model, b['x'], cfg, device).float().cpu().numpy() if len(ids) else np.empty(0, np.float32)
        y = b['y'].numpy()
        ic, ric = correlations(p, y)
        a = np.full(len(data.ticks), np.nan, np.float32)
        a[ids] = p
        alpha.append(a)
        dates.append(t)
        rows.append(dict(date_idx=t, date=data.dates[t], ic=ic, rankic=ric, n_label=int(np.isfinite(y).sum())))
        if hasattr(model, 'gate_weights'):
            w = model.gate_weights(b['x'])
            if w is not None:
                gates.append(w.float().cpu().numpy())
    return np.array(dates), np.stack(alpha), pd.DataFrame(rows), np.stack(gates) if gates else None


def run_window(model, data, splits, cfg, out, device):
    loaders = [PanelLoader(data, ix, cfg, device, shuffle=i == 0) for i, ix in enumerate(splits)]
    best = fit(model, loaders, cfg, out, device)
    return best, predict(model, loaders[2], cfg, device)


def write_config(out, cfg, name, data):
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(asdict(cfg), model_name=name, prepared_metadata=data.meta, windows=data.windows)
    (out/'config.json').write_text(json.dumps(settings, default=str, ensure_ascii=False, indent=2), encoding='utf-8')


def save_results(out, data, predictions, model, extra=None):
    """先拼接所有样本外日期，再计算整体指标；不对各窗口ICIR取平均。"""
    ix = np.concatenate([p[0] for p in predictions])
    if np.any(np.diff(ix) != 1):
        raise ValueError('测试日期有重复或断档')
    frame = pd.concat([p[2] for p in predictions], ignore_index=True)
    np.save(out/'alpha.npy', np.concatenate([p[1] for p in predictions]))
    np.save(out/'alpha_dates.npy', data.dates[ix])
    np.save(out/'alpha_ticks.npy', data.ticks)
    if predictions[0][3] is not None:
        np.save(out/'gate_weights.npy', np.concatenate([p[3] for p in predictions]))
    frame.to_csv(out/'daily_metrics.csv', index=False)
    result = dict(IC=frame.ic.mean(), RankIC=frame.rankic.mean(),
                  ICIR_daily=frame.ic.mean()/frame.ic.std() if frame.ic.std() > 0 else np.nan,
                  RankICIR_daily=frame.rankic.mean()/frame.rankic.std() if frame.rankic.std() > 0 else np.nan,
                  parameters=sum(p.numel() for p in model.parameters()),
                  evaluated_days=int(frame.rankic.notna().sum()), predicted_days=len(ix))
    result.update(extra or {})
    pd.DataFrame([result]).to_csv(out/'metrics.csv', index=False)
    print(result, flush=True)
    return result
