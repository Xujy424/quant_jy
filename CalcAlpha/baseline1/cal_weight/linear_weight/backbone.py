"""线性模型后端：共享每日 Gram 缓存、参数路径和批量预测。"""
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from typing import Callable

import numpy as np
from scipy.linalg.blas import ssyrk

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from CalcAlpha.baseline.cal_weight.backbone import (
    process_features, load_data, rolling_cache, window_record, save_output
)
from CalcAlpha.baseline.cal_weight.linear_weight.math_utils import symmetric_eigen


def calc_stats(x, y, tri):
    """Calculate daily Gram, XY moments and feature means after preprocessing."""
    if y is None:
        return None
    n = len(y)
    z = np.asfortranarray(np.nan_to_num(x, nan=0.0))
    G = ssyrk(1.0 / n, z, lower=1)
    g = z @ (y / n)
    return G[tri], g, z.mean(axis=1, dtype=np.float64)


def unpack(packed, tri, f):
    G = np.empty((f, f), dtype=packed.dtype)
    G[tri] = packed
    G[(tri[1], tri[0])] = packed
    return G


def aggregate(cache, start, stop, f, tri):
    G = np.zeros(len(tri[0]), dtype=np.float64)
    g = np.zeros(f)
    n = 0
    for t in range(start, stop):
        stats = cache[t]
        if stats is not None:
            gram, xy, _ = stats
            G += gram
            g += xy
            n += 1
    return G, g, n


def merge(a, b):  # 用于选好 alpha 后，合并训练集和验证集的统计量，再重新拟合
    return tuple(x + y for x, y in zip(a, b))


@dataclass(frozen=True)
class ModelSpec:
    name: str
    alphas: tuple
    solver: Callable
    metadata: dict

def model_spec(name, solver, alpha, alpha_grid=None, **metadata):
    grid = tuple(alpha_grid) if alpha_grid is not None else tuple(
        alpha*k for k in (100, 10, 3, 1, 1/3, .1, .01))
    if not grid or any(not np.isfinite(a) or a < 0 for a in grid):
        raise ValueError('alpha 网格必须非空，且包含非负有限值')
    return ModelSpec(name, tuple(sorted(set(grid), reverse=True)), solver, metadata)


def fit_paths(summary, specs, f, tri, max_iter, tol):
    """共享特征分解和 alpha 降序 Warm Start；还原全量因子索引。"""
    packed, g, n = summary
    if n == 0:
        raise ValueError('训练窗口没有有效截面')
    G = unpack(packed / n, tri, f)
    mask = np.diag(G) > 0
    G, g = G[np.ix_(mask, mask)], g[mask] / n
    spectrum = symmetric_eigen(G) if len(g) else None
    paths = []
    for spec in specs:
        initial = np.zeros(len(g))
        for alpha in spec.alphas:
            if not len(g):
                w, converged = initial, True
            else:
                w, converged = spec.solver(G, g, spectrum, alpha, initial, max_iter, tol)
            converged = bool(converged and np.isfinite(w).all())
            if converged:
                initial = w
            full = np.full(f, np.nan)
            full[mask] = w
            paths.append((spec, alpha, full, converged))
    return paths


def score_metrics(cache, start, stop, paths, tri, f):
    """充分统计量直接计算每日 CCC、Pearson IC、预测截面标准差。"""
    W = np.nan_to_num(np.column_stack([p[2] for p in paths]), nan=0.)
    ccc, ic, std = np.zeros((3, len(paths)))
    n = 0
    for t in range(start, stop):
        stats = cache[t]
        if stats is None:
            continue
        packed, g, mean_x = stats
        G = unpack(packed, tri, f)
        cov = g @ W
        second = np.sum(W * (G @ W), axis=0)
        sd = np.sqrt(np.maximum(second - (mean_x @ W)**2, 0.))
        ccc += np.clip(2*cov / (np.maximum(second, 0.) + 1.), -1., 1.)
        daily_ic = np.divide(cov, sd, out=np.zeros_like(cov), where=sd > 1e-12)
        ic += np.clip(daily_ic, -1., 1.)
        std += sd
        n += 1
    if n == 0:
        return {k: np.full(len(paths), -np.inf) for k in ('ccc', 'ic', 'pred_std')}
    return dict(ccc=ccc/n, ic=ic/n, pred_std=std/n)


def score_paths(cache, start, stop, paths, tri, f):
    """兼容旧接口，返回每日平均 CCC。"""
    return score_metrics(cache, start, stop, paths, tri, f)['ccc']


def calculate_weights(specs, source=None, data_root=None, train_days=504,
                      valid_days=42, test_days=21, min_N_coverage=.1,
                      lag=1, winsor=(.01, .99), refit=True,
                      max_iter=5000, tol=1e-6, valid_metric='ccc', output_dir='.'):
    """原线性训练流程，仅共同流程委托给上层 backbone。"""
    if valid_metric not in ('ccc', 'ic'):
        raise ValueError("valid_metric 必须为 'ccc' 或 'ic'")
    dates, ticks, signal, returns, stock_valid, names, data_root = load_data(source, data_root)
    T, F, N = signal.shape
    tri = np.tril_indices(F)
    keys = list(dict.fromkeys(s.name for s in specs))
    if not keys:
        raise ValueError('模型列表不能为空')
    values = {k: np.full((T, N), np.nan, np.float32) for k in keys}
    weights, records = {k: {} for k in keys}, {k: [] for k in keys}

    for a, b, c, d, ts, te, cache in rolling_cache(
        signal, returns, stock_valid, lambda x, y: calc_stats(x, y, tri),
        train_days, valid_days, test_days, lag, min_N_coverage, winsor
    ):
        train = aggregate(cache, a, b, F, tri)
        paths = fit_paths(train, specs, F, tri, max_iter, tol)
        metrics = score_metrics(cache, c, d, paths, tri, F)
        scores = metrics[valid_metric]
        selected = []
        for k in keys:
            valid = [j for j, p in enumerate(paths)
                     if p[0].name == k and p[3] and np.isfinite(scores[j])]
            if not valid:
                raise RuntimeError(f'{k}: 窗口 {ts} 无有效收敛参数')
            selected.append(max(valid, key=lambda j: scores[j]))

        final = [paths[j] for j in selected]
        if refit:
            merged = merge(train, aggregate(cache, c, d, F, tri))
            final = fit_paths(merged, [replace(p[0], alphas=(p[1],)) for p in final],
                              F, tri, max_iter, tol)

        for j, (spec, alpha, w, converged) in zip(selected, final):
            k = spec.name
            if not converged:
                raise RuntimeError(f'{k}: 窗口 {ts} refit 未收敛')
            weights[k][dates[ts]] = w
            count = np.count_nonzero(np.isfinite(w)&(w!=0))
            records[k].append(dict(
                window_record(dates, a, b, c, d, ts, te),
                alpha=alpha, **spec.metadata, refit=refit, selected=count,
                validation_metric=valid_metric, validation_ccc=metrics['ccc'][j],
                validation_ic=metrics['ic'][j], validation_pred_std=metrics['pred_std'][j]
            ))
            metadata = ''.join(f', {key}={v}' for key, v in spec.metadata.items())
            print(f'{k}: {ts}/{T}, alpha={alpha:.6g}{metadata}, selected={count}, '
                  f'validation_ccc={metrics["ccc"][j]:.6f}, '
                  f'validation_ic={metrics["ic"][j]:.6f}, '
                  f'pred_std={metrics["pred_std"][j]:.6f}', flush=True)

        W = np.nan_to_num(np.column_stack([p[2] for p in final]), nan=0.).astype(np.float32)
        active = (W != 0).astype(np.float32)
        for t in range(ts, te):
            x, _, _ = process_features(signal[t], stock_valid[t], min_N_coverage, winsor)
            has = np.isfinite(x).T.astype(np.float32) @ active > 0
            pred = np.nan_to_num(x, nan=0.).T @ W
            for j, k in enumerate(keys):
                values[k][t] = np.where(has[:, j], pred[:, j], np.nan)

    return {k: save_output(k, dates, ticks, values[k], data_root, names,
                           weights[k], records[k], 'weights', output_dir)
            for k in keys}
