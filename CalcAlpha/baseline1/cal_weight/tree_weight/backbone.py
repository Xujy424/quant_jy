"""树模型通用样本组织及逐日评价，不依赖具体树库。"""
from time import perf_counter
import numpy as np

from CalcAlpha.baseline.cal_weight.backbone import (
    process_features, load_data, rolling_cache, window_record, save_output
)


def encode_day(x, y):
    """F×n -> n×F；保留原生 NaN，连续 float32 减少内存与复制。"""
    return np.ascontiguousarray(x.T, dtype=np.float32), np.asarray(y, dtype=np.float32)


def collect_samples(cache, days):
    """组织截面样本及每日等权权重。"""
    xs, ys = zip(*(cache[t] for t in days if cache[t] is not None))
    counts = np.array([len(y) for y in ys], dtype=np.int64)
    y = np.concatenate(ys)
    weight = np.repeat(
        (counts.mean() / counts).astype(np.float32), counts
    )
    return list(xs), y, counts, weight


def label_stats(counts, y):
    """预计算每日标签统计量。"""
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    y = np.asarray(y, dtype=np.float64)
    mean = np.add.reduceat(y, starts) / counts
    var = np.maximum(
        np.add.reduceat(y*y, starts) / counts - mean**2, 0.
    )
    return starts, counts, y, mean, var, np.sqrt(var)


def daily_metrics(pred, stats):
    """计算每日等权 CCC、IC 和预测值标准差。"""
    starts, counts, y, my, vy, sy = stats
    p = np.asarray(pred, dtype=np.float64)

    mp = np.add.reduceat(p, starts) / counts
    vp = np.maximum(
        np.add.reduceat(p*p, starts) / counts - mp**2, 0.
    )

    sp = np.sqrt(vp)
    cov = np.add.reduceat(p*y, starts) / counts - mp*my

    den_ic = sp*sy
    den_ccc = vp+vy+(mp-my)**2

    ic = np.divide(cov, den_ic, out=np.zeros_like(cov),
                   where=den_ic > 1e-12)

    ccc = np.divide(2*cov, den_ccc, out=np.zeros_like(cov),
                    where=den_ccc > 1e-12)

    return dict(
        ccc=np.clip(ccc, -1., 1.).mean(),
        ic=np.clip(ic, -1., 1.).mean(),
        pred_std=sp.mean()
    )



def run_tree(fit_model, source, data_root, train_days, valid_days, test_days,
             lag, min_cov, winsor, name, valid_metric, refit, output_dir, prepare_workers=4):
    """树模型共用滚动流程；fit_model 返回预测函数、重要性、参数、轮数和验证指标。"""
    mark = perf_counter()
    dates, ticks, signal, returns, stock_valid, names, data_root = load_data(source, data_root)
    T, _, N = signal.shape
    values = np.full((T, N), np.nan, np.float32)
    importance, records = {}, []

    mark = perf_counter()
    for a, b, c, d, ts, te, cache in rolling_cache(
        signal, returns, stock_valid, encode_day,
        train_days, valid_days, test_days, lag, min_cov, winsor,
        compact=True, prepare_workers=prepare_workers
    ):
        print(
            f'{name}: {ts}/{T}, '
            f'train={dates[a]:%Y-%m-%d}~{dates[b-1]:%Y-%m-%d}, '
            f'valid={dates[c]:%Y-%m-%d}~{dates[d-1]:%Y-%m-%d}, '
            f'prepare={perf_counter()-mark:.2f}s, training...',
            flush=True
        )
        mark = perf_counter()
        predict, gain, chosen, rounds, metrics, tuned = fit_model(cache, a, b, c, d)
        fit_seconds = perf_counter()-mark
        mark = perf_counter()
        importance[dates[ts]] = gain
        used = np.isfinite(gain) & (gain > 0)
        for t in range(ts, te):
            x, _, eligible = process_features(
                signal[t], stock_valid[t], min_cov, winsor, compact=True
            )
            has = np.isfinite(x[used]).any(axis=0)
            if has.any():
                values[t, np.flatnonzero(eligible)[has]] = predict(
                    np.ascontiguousarray(x[:, has].T, dtype=np.float32)
                )
        records.append(dict(
            window_record(dates, a, b, c, d, ts, te), **chosen, refit=refit,
            best_iteration=rounds, selected=np.count_nonzero(used),
            validation_metric=valid_metric, validation_ccc=metrics['ccc'],
            validation_ic=metrics['ic'], validation_pred_std=metrics['pred_std']
        ))
        metadata = ''.join(f', {k}={v}' for k, v in tuned.items())
        print(
            f'{name}: {ts}/{T}, '
            f'trees={rounds}{metadata}, '
            f'selected={np.count_nonzero(used)}, '
            f'validation_ccc={metrics["ccc"]:.6f}, '
            f'validation_ic={metrics["ic"]:.6f}, '
            f'pred_std={metrics["pred_std"]:.6f}, '
            f'fit={fit_seconds:.2f}s',
            flush=True
        )
        mark = perf_counter()
    return save_output(name, dates, ticks, values, data_root, names,
                       importance, records, 'importance', output_dir)


def model_candidates(
        base, 
        params, param_grid, 
        default_grid
    ):
    """保留显式候选字典的参数搜索方式。"""
    base = dict(base, **(params or {}))
    candidates = [dict(base, **p) for p in (
        default_grid if param_grid is None else param_grid
    )]
    if not candidates:
        raise ValueError('param_grid 不能为空')
    return candidates


# 多参数联合网格搜索
# param_grid = [
#     dict(num_leaves=k, min_child_samples=n)
#     for k in (7, 15, 31)
#     for n in (100, 500, 1000)
# ]


def tuned_params(candidates, chosen):
    """提取参与网格搜索的最优参数。"""
    return {
        k: v for k, v in chosen.items()
        if any(p.get(k) != v for p in candidates)
    }
