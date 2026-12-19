"""树模型通用样本组织及逐日评价，不依赖具体树库。"""
import numpy as np


def encode_day(x, y):
    """F×n -> n×F；保留原生 NaN，连续 float32 减少内存与复制。"""
    return np.ascontiguousarray(x.T, dtype=np.float32), np.asarray(y, dtype=np.float32)


def collect_samples(cache, days):
    """返回分块样本、标签、每日样本数和均值为 1 的每日等权样本权重。"""
    blocks = [cache[t] for t in days if cache[t] is not None]
    if not blocks:
        raise ValueError('训练/验证窗口没有有效截面')
    xs, ys = zip(*blocks)
    counts = np.array([len(y) for y in ys], dtype=np.int64)
    y = np.concatenate(ys)
    weight = np.repeat((counts.sum()/(len(counts)*counts)).astype(np.float32), counts)
    return list(xs), y, counts, weight


def daily_metrics(counts, y):
    """固定标签统计量预计算；每次评价只做分段归约，无逐日 Python 循环。"""
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    y = np.asarray(y, dtype=np.float64)
    mean_y = np.add.reduceat(y, starts)/counts
    var_y = np.maximum(np.add.reduceat(y*y, starts)/counts - mean_y**2, 0.)

    def evaluate(pred):
        p = np.asarray(pred, dtype=np.float64)
        mean_p = np.add.reduceat(p, starts)/counts
        var_p = np.maximum(np.add.reduceat(p*p, starts)/counts - mean_p**2, 0.)
        cov = np.add.reduceat(p*y, starts)/counts - mean_p*mean_y
        std = np.sqrt(var_p)
        den_ic = std*np.sqrt(var_y)
        den_ccc = var_p+var_y+(mean_p-mean_y)**2
        ic = np.divide(cov, den_ic, out=np.zeros_like(cov), where=den_ic > 1e-12)
        ccc = np.divide(2*cov, den_ccc, out=np.zeros_like(cov), where=den_ccc > 1e-12)
        return dict(ccc=np.clip(ccc, -1., 1.).mean(),
                    ic=np.clip(ic, -1., 1.).mean(), pred_std=std.mean())
    return evaluate


def make_feval(counts, y, metric):
    """LightGBM 评价适配；metric 放首位，供 first_metric_only 早停。"""
    evaluate = daily_metrics(counts, y)
    order = (metric, 'ic' if metric == 'ccc' else 'ccc', 'pred_std')

    def feval(pred, _):
        scores = evaluate(pred)
        return [(k, float(scores[k]), True) for k in order]
    return feval


def run_tree(fit_model, source, data_root, train_days, valid_days, test_days,
             lag, min_cov, winsor, name, valid_metric, refit, output_dir):
    """树模型共用滚动流程；fit_model 返回预测函数、重要性、参数、轮数和验证指标。"""
    from CalcAlpha.baseline.cal_weight.backbone import (
        process_features, load_data, rolling_cache, window_record, save_output
    )
    if valid_metric not in ('ccc', 'ic'):
        raise ValueError("valid_metric 必须为 'ccc' 或 'ic'")
    dates, ticks, signal, returns, stock_valid, names, data_root = load_data(source, data_root)
    T, _, N = signal.shape
    values = np.full((T, N), np.nan, np.float32)
    importance, records = {}, []

    for a, b, c, d, ts, te, cache in rolling_cache(
        signal, returns, stock_valid, encode_day,
        train_days, valid_days, test_days, lag, min_cov, winsor
    ):
        predict, gain, chosen, rounds, metrics = fit_model(cache, a, b, c, d)
        importance[dates[ts]] = gain
        used = np.isfinite(gain) & (gain > 0)
        for t in range(ts, te):
            x, _, _ = process_features(signal[t], stock_valid[t], min_cov, winsor)
            has = np.isfinite(x[used]).any(axis=0)
            if has.any():
                values[t, has] = predict(np.ascontiguousarray(x[:, has].T, dtype=np.float32))
        records.append(dict(
            window_record(dates, a, b, c, d, ts, te), **chosen, refit=refit,
            best_iteration=rounds, selected=np.count_nonzero(used),
            validation_metric=valid_metric, validation_ccc=metrics['ccc'],
            validation_ic=metrics['ic'], validation_pred_std=metrics['pred_std']
        ))
        print(f'{name}: {ts}/{T}, trees={rounds}, selected={np.count_nonzero(used)}, '
              f'validation_ccc={metrics["ccc"]:.6f}, validation_ic={metrics["ic"]:.6f}, '
              f'pred_std={metrics["pred_std"]:.6f}', flush=True)
    return save_output(name, dates, ticks, values, data_root, names,
                       importance, records, 'importance', output_dir)


def model_candidates(base, params, param_grid, default_grid):
    """保留显式候选字典的参数搜索方式。"""
    base = dict(base, **(params or {}))
    candidates = [dict(base, **p) for p in (
        default_grid if param_grid is None else param_grid
    )]
    if not candidates:
        raise ValueError('param_grid 不能为空')
    return candidates
