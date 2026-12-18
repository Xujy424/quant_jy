"""滚动线性因子聚合：每日等权 MSE，单次截面处理，紧凑 Gram 缓存。"""
from pathlib import Path
import sys
from dataclasses import dataclass, replace
from typing import Callable
import numpy as np
import pandas as pd
from scipy.linalg.blas import ssyrk

if not __package__:
    for parent in Path(__file__).resolve().parents:
        if (parent / 'CalcAlpha').is_dir():
            sys.path.insert(0, str(parent))
            break

if __package__:
    from .math_utils import symmetric_eigen
else:
    from math_utils import symmetric_eigen



def process_features(raw, universe, min_cov=.1,
                     winsor=(.01, .99), raw_y=None):
    """共同截面筛选、因子覆盖率筛选、去极值及标准化。"""
    eligible = np.asarray(universe, dtype=bool).copy()
    if raw_y is not None:
        eligible &= (np.isfinite(raw_y) & np.isfinite(raw).any(axis=0))
    n = eligible.sum()
    x = np.full(raw.shape, np.nan, dtype=np.float32)
    if n < 2:
        return x, None, eligible

    # 因子筛选：只决定哪些因子参与 X
    z = np.array(raw[:, eligible], dtype=np.float32)
    z[~np.isfinite(z)] = np.nan
    count = np.isfinite(z).sum(axis=1)
    ids = np.flatnonzero((count >= 2) & (count >= min_cov * n))

    # X：沿股票截面去极值、标准化
    if len(ids):
        z = z[ids]
        lower, upper = np.nanquantile(z, winsor, axis=1, keepdims=True)
        np.clip(z, lower, upper, out=z)
        z -= np.nanmean(z, axis=1, keepdims=True)
        sd = np.nanstd(z, axis=1, keepdims=True)
        good = np.isfinite(sd[:, 0]) & (sd[:, 0] > 0)
        x[np.ix_(ids[good], eligible)] = z[good] / sd[good]

    # Y：沿相同股票截面去极值、标准化
    y = None
    if raw_y is not None:
        y = np.array(raw_y[eligible], dtype=np.float64)
        np.clip(y, *np.quantile(y, winsor), out=y)
        y -= y.mean()
        sd = y.std()
        y = y / sd if np.isfinite(sd) and sd > 0 else None

    return x, y, eligible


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
    return ModelSpec(name, tuple(sorted(set(grid), reverse=True)), solver, metadata)


def fit_paths(summary, specs, f, tri, max_iter, tol):
    """通用参数路径：构造共同统计量、调用外部求解器、还原全局因子索引。"""
    packed, g, n = summary
    G = unpack(packed / n, tri, f)
    mask = np.diag(G) > 0
    G, g = G[np.ix_(mask, mask)], g[mask] / n
    spectrum = symmetric_eigen(G) if len(g) else None
    paths = []
    for spec in specs:
        initial = np.zeros(len(g))
        for alpha in spec.alphas:
            w, converged = (
                spec.solver(G, g, spectrum, alpha, initial, max_iter, tol)
                if len(g) else (initial, True)
            )
            initial = w
            full = np.full(f, np.nan)
            full[mask] = w
            paths.append((spec, alpha, full, converged))
    return paths


def score_paths(cache, start, stop, paths, tri, f):
    """每日 CCC：由充分统计量直接计算。"""
    W = np.nan_to_num(np.column_stack([p[2] for p in paths]), nan=0.)
    score = np.zeros(len(paths))
    n = 0
    for t in range(start, stop):
        stats = cache[t]
        if stats is None:
            continue
        packed, g, _ = stats
        G = unpack(packed, tri, f)
        num = 2 * (g @ W)
        den = np.sum(W * (G @ W), axis=0) + 1.
        score += np.clip(num / den, -1., 1.)
        n += 1
    return score / n if n else np.full(len(paths), -np.inf)


def cache_day(t, signal, returns, stock_valid, cache, last_fit, lag, min_cov, tri, winsor):
    if t < last_fit - lag:
        x, y, eligible = process_features(
            signal[t], stock_valid[t], min_cov, winsor,
            raw_y=returns[t + lag]
        )
        cache[t] = calc_stats(x[:, eligible], y, tri)


def calculate_weights(specs, source=None, data_root=None, train_days=504,
                      valid_days=62, test_days=62, min_N_coverage=.1,
                      lag=1, winsor=(.01, .99),
                      refit=True, max_iter=5000, tol=1e-6):
    from CalcAlpha.baseline.data_utils import (ROOT, DATA_ROOT, load_signal,
        load_binary, load_stock_valid, save_factor)
    source = ROOT if source is None else source
    data_root = DATA_ROOT if data_root is None else data_root
    dates, ticks, signal = load_signal(source)
    T, F, N = signal.shape
    stock_valid = load_stock_valid(dates, ticks, data_root)
    returns = load_binary(Path(source)/'vwap_ret.bin', (T, N))
    names = np.load(Path(source)/'factor_name.npy', allow_pickle=True)
    history = train_days + valid_days + 2*lag
    last_fit = history + ((T-1-history)//test_days)*test_days
    tri = np.tril_indices(F)
    keys = list(dict.fromkeys(s.name for s in specs))
    values = {k:np.full((T,N),np.nan,np.float32) for k in keys}
    weights, records = {k:{} for k in keys}, {k:[] for k in keys}
    cache = {}
    cursor = 0

    for ts in range(history,T,test_days):
        a = ts-history
        b = a+train_days
        c = b+lag
        d = c+valid_days
        te = min(T,ts+test_days)
        for t in list(cache):
            if t < a:
                del cache[t]
        while cursor < ts:
            cache_day(cursor, signal, returns, stock_valid, cache, last_fit, lag, min_N_coverage, tri, winsor)
            cursor += 1
        train = aggregate(cache,a,b,F,tri)
        paths = fit_paths(train,specs,F,tri,max_iter,tol)
        scores = score_paths(cache,c,d,paths,tri,F)

        selected = []
        for k in keys:
            ix = [j for j,p in enumerate(paths) if p[0].name==k]
            valid = [j for j in ix if paths[j][3] and np.isfinite(scores[j])]
            j = max(valid, key=lambda i:scores[i])
            selected.append((j,paths[j]))    # 当前key模型下scorce最大的alpha path

        if refit:
            merged = merge(train,aggregate(cache,c,d,F,tri))
            final = fit_paths(
                merged,
                [replace(p[0], alphas=(p[1],)) for _,p in selected],
                F,tri,max_iter,tol
            )
        else:
            final = [p for _,p in selected]

        for (j,_),p in zip(selected,final):
            spec,alpha,w,converged = p
            k = spec.name
            weights[k][dates[ts]] = w
            count = np.count_nonzero(np.isfinite(w)&(w!=0))
            records[k].append(dict(
                train_start=dates[a],train_end=dates[b-1],
                valid_start=dates[c],valid_end=dates[d-1],
                test_start=dates[ts],test_end=dates[te-1],
                alpha=alpha, **spec.metadata,
                validation_ccc=scores[j],
                refit=refit,
                selected=count
            ))
            metadata = ', '.join(f'{k}={v}' for k, v in spec.metadata.items())
            print(
                f'{k}: {ts}/{T}, alpha={alpha:.6g}'
                f'{", " + metadata if metadata else ""}, '
                f'selected={count}, validation_ccc={scores[j]:.6f}',
                flush=True
            )
        
        W = np.nan_to_num(np.column_stack([p[2] for p in final]),nan=0.).astype(np.float32)
        active = (W != 0).astype(np.float32)
        for t in range(ts,te):
            cache_day(t, signal, returns, stock_valid, cache, last_fit, lag, min_N_coverage, tri, winsor)
            x, _, _ = process_features(
                signal[t], stock_valid[t], min_N_coverage, winsor
            )# has是一个布尔掩码, 判断每只股票对于每个模型，是否至少拥有一个权重非零且因子值有效的因子。
            has = np.isfinite(x).T.astype(np.float32) @ active > 0
            pred = np.nan_to_num(x,nan=0.).T @ W
            for j,k in enumerate(keys):
                values[k][t] = np.where(has[:,j],pred[:,j],np.nan)
            cursor += 1

    result = {}
    for k in keys:
        result[k] = save_factor(k,dates,ticks,values[k],data_root)
        pd.DataFrame.from_dict(weights[k],orient='index',columns=names).rename_axis('signal_date').to_csv(k+'_weights.csv')
        pd.DataFrame(records[k]).to_csv(k+'_validation.csv',index=False)
    return result

