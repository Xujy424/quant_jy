"""截面排序和回归损失；不使用 IC 训练。"""
import torch
import torch.nn.functional as F

def loss_fn(pred,y,cfg):
    mask=torch.isfinite(y)
    p=pred[mask].float(); y=y[mask].float()
    if p.numel()<2: return None
    if cfg.loss=='pairwise':
        # 均匀随机采样股票对，去掉相同收益的股票对，无需构造 N² 矩阵。
        i,j=torch.randint(p.numel(),(2,cfg.pairs),device=p.device)
        delta=y[i]-y[j]; valid=delta!=0
        if not valid.any(): return None
        return F.softplus(-delta[valid].sign()*(p[i[valid]]-p[j[valid]])).mean()
    y=y*cfg.return_scale
    if cfg.loss=='mse': return F.mse_loss(p,y)
    if cfg.loss=='rmse': return (F.mse_loss(p,y)+1e-8).sqrt()
    if cfg.loss=='mae': return F.l1_loss(p,y)
    if cfg.loss=='huber': return F.huber_loss(p,y,delta=cfg.huber_delta)
    raise ValueError(f'未知 loss: {cfg.loss}')


