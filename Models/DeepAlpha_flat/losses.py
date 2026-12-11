"""统一损失：每个交易日等权；有效标签参与训练，NaN不填零。"""
import torch
import torch.nn.functional as F


def loss_fn(pred, target, cfg, generator=None):
    # 标签保留在CPU，先筛选有限值，避免GPU动态布尔索引同步。
    ix = torch.nonzero(torch.isfinite(target), as_tuple=True)[0]
    if ix.numel() < 2:
        return None
    y = target[ix].float()
    p = pred.float().index_select(0, ix.to(pred.device, non_blocking=True))
    if cfg.loss == 'pairwise':
        # 在CPU采样并剔除同收益股票对，不触发GPU动态索引同步。
        i, j = torch.randint(len(p), (2, cfg.pairs), generator=generator)
        delta = y[i] - y[j]
        valid = delta != 0
        if not valid.any():
            return None
        i, j = i[valid].to(pred.device), j[valid].to(pred.device)
        sign = delta[valid].sign().to(pred.device)
        return F.softplus(-sign * (p[i]-p[j])).mean()
    if cfg.loss == 'ccc' and y.max() == y.min():
        return None
    y = y.to(pred.device, non_blocking=True)
    y = y * cfg.return_scale
    if cfg.loss == 'ccc':
        # FP32、总体二阶矩，常数标签没有截面监督。
        pm, ym = p.mean(), y.mean()
        pc, yc = p - pm, y - ym
        den = pc.square().mean() + yc.square().mean() + (pm - ym).square()
        return 1 - 2 * (pc * yc).mean() / den.clamp_min(1e-8)
    if cfg.loss == 'huber':
        return F.huber_loss(p, y, delta=cfg.huber_delta)
    if cfg.loss == 'mae':
        return F.l1_loss(p, y)
    if cfg.loss == 'mse':
        return F.mse_loss(p, y)
    if cfg.loss == 'rmse':
        return (F.mse_loss(p, y) + 1e-8).sqrt()
    raise ValueError(f'未知损失: {cfg.loss}')
