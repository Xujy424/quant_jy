"""普通截面损失：有限标签参与计算，每日等权。"""
from functools import partial
import torch
import torch.nn.functional as F


def ccc(p, y, generator=None, return_scale=1.):
    # CPU 检查常数标签，FP32 计算总体二阶矩。
    if y.max() == y.min():
        return None
    y = y.to(p.device, non_blocking=True) * return_scale
    pm, ym = p.mean(), y.mean()
    pc, yc = p - pm, y - ym
    den = pc.square().mean() + yc.square().mean() + (pm - ym).square()
    return 1 - 2 * (pc * yc).mean() / den.clamp_min(1e-8)


def ic(p, y, generator=None):
    """1-Pearson IC；FP32，总体二阶矩，常数标签跳过。"""
    if y.max() == y.min():
        return None
    y = y.to(p.device, non_blocking=True)
    p, y = p - p.mean(), y - y.mean()
    den = (p.square().mean() * y.square().mean()).clamp_min(1e-12).sqrt()
    return 1 - (p * y).mean() / den


def pairwise(p, y, generator=None, pairs=16384):
    # CPU 采样并剔除同收益股票对，避免动态 GPU 布尔索引。
    i, j = torch.randint(len(p), (2, pairs), generator=generator)
    delta = y[i] - y[j]
    valid = delta != 0
    if not valid.any():
        return None
    i, j = i[valid].to(p.device), j[valid].to(p.device)
    sign = delta[valid].sign().to(p.device)
    return F.softplus(-sign * (p[i]-p[j])).mean()


def pointwise(fn, p, y, generator=None, return_scale=1., **kwargs):
    return fn(p, y.to(p.device, non_blocking=True) * return_scale, **kwargs)


def rmse(p, y):
    return (F.mse_loss(p, y) + 1e-8).sqrt()


LOSSES = {
    'ccc': ccc,
    'ic': ic,
    'pairwise': pairwise,
    'mse': partial(pointwise, F.mse_loss),
    'mae': partial(pointwise, F.l1_loss),
    'rmse': partial(pointwise, rmse),
    'huber': partial(pointwise, F.huber_loss),
}


def loss_fn(pred, target, name, params=None, generator=None):
    """统一有限标签筛选；target 为 CPU Tensor，pred 保留梯度。"""
    ix = torch.nonzero(torch.isfinite(target), as_tuple=True)[0]
    if ix.numel() < 2:
        return None
    y = target[ix].float()
    p = pred.float().index_select(0, ix.to(pred.device, non_blocking=True))
    return LOSSES[name](p, y, generator=generator, **(params or {}))
