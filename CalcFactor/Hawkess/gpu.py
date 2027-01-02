"""F01 的二维 Hawkes 批量拟合。"""
import numpy as np

from CalcFactor.Hawkess import hawkes


def fit_batch(streams, params, device):
    import torch

    # 按事件数分组，限制每批填充和显存开销。
    ordered = sorted(streams, key=lambda item: len(item[1][0]))
    offset = 0
    while offset < len(ordered):
        limit = min(offset + 64, len(ordered))
        while limit > offset + 1 and (limit - offset) * len(ordered[limit - 1][1][0]) > 500_000:
            limit -= 1
        yield from _fit_group(ordered[offset:limit], params, device, torch)
        offset = limit


def _fit_group(group, params, device, torch):
    batch = len(group)
    width = max(len(stream[0]) for _, stream in group)
    counts = np.array([np.bincount(s[1], minlength=2) for _, s in group])
    duration = np.array([s[4] for _, s in group])
    best = [None] * batch
    retry = np.zeros(batch, dtype=bool)

    # 每个 beta 共用一批事件设计矩阵，午休间隔和同时间戳顺序沿用原事件流。
    for beta in params.beta_grid:
        design = np.zeros((batch, 2, width, 3))
        integral = np.empty((batch, 3))
        for i, (_, (times, kinds, _, _, end)) in enumerate(group):
            states = hawkes._states_numba(times, kinds.astype(np.int64), 2, beta)
            for side in range(2):
                n = counts[i, side]
                design[i, side, :n, 0] = 1
                design[i, side, :n, 1:] = beta * states[kinds == side]
            integral[i] = [end, *np.bincount(
                kinds, weights=-np.expm1(-beta * (end - times)), minlength=2)]
        x = torch.as_tensor(design, device=device).reshape(batch * 2, width, 3)
        cost = torch.as_tensor(integral, device=device).repeat_interleave(2, dim=0)
        mask = x[:, :, 0]
        padding = 1 - mask
        squared_transpose = x.square().transpose(1, 2)
        lower = x.new_tensor([np.exp(-24), 0, 0])
        upper = x.new_tensor([np.exp(12), .98, .98])
        theta = lower.expand(batch * 2, 3).clone()
        theta[:, 0] = torch.as_tensor(
            np.clip(counts.ravel() / duration.repeat(2), np.exp(-24), np.exp(12)),
            device=device)
        step = torch.ones_like(theta[:, :1])

        # 固定 beta 后强度对参数是线性的。按目标类型并行做投影梯度和回溯。
        for _ in range(120):
            intensity = (x @ theta.unsqueeze(-1)).squeeze(-1) + padding
            loss = (theta * cost).sum(1) - intensity.log().sum(1)
            inverse = mask / intensity
            gradient = cost - (x.transpose(1, 2) @ inverse.unsqueeze(-1)).squeeze(-1)
            curvature = (squared_transpose @ inverse.square().unsqueeze(-1)).squeeze(-1)
            proposal = (theta - step * gradient / curvature.clamp_min(1e-12)).clamp(lower, upper)
            new_intensity = (x @ proposal.unsqueeze(-1)).squeeze(-1) + padding
            new_loss = (proposal * cost).sum(1) - new_intensity.log().sum(1)
            accepted = (new_loss <= loss + 1e-10).unsqueeze(1)
            theta = torch.where(accepted, proposal, theta)
            step = torch.where(accepted, (step * 1.1).clamp_max(1), step * .5)

        # 无约束最优解只有满足稳定性及收敛条件时才能直接使用。
        intensity = (x @ theta.unsqueeze(-1)).squeeze(-1) + padding
        gradient = cost - (x.transpose(1, 2) @ (mask / intensity).unsqueeze(-1)).squeeze(-1)
        residual = (theta - (theta - gradient / cost.clamp_min(1)).clamp(lower, upper)).abs()
        valid = (residual.amax(1).reshape(batch, 2).amax(1) < 1e-7).cpu().numpy()
        scores = (intensity.log().sum(1) - (theta * cost).sum(1)).reshape(batch, 2).sum(1).cpu().numpy()
        for i, row in enumerate(theta.reshape(batch, 2, 3).cpu().numpy()):
            excitation = row[:, 1:]
            retry[i] |= (not valid[i] or not np.isfinite(scores[i])
                         or hawkes._spectral_radius(excitation) >= .98)
            if best[i] is None or scores[i] > best[i].loglik:
                best[i] = hawkes.HawkesFit(row[:, 0], excitation, beta, scores[i], counts[i], True)

    # 任一候选需要稳定性约束或未收敛时，沿用原求解器完整比较 beta。
    for i, (position, stream) in enumerate(group):
        fit = best[i]
        if retry[i]:
            fit = hawkes.fit_hawkes(stream[0], stream[1], 2, duration=stream[4],
                                    beta_grid=params.beta_grid, min_events=params.min_events,
                                    assume_sorted=True)
        yield position, fit, stream
