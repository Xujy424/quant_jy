"""线性/树模型共用流程：数据、截面、滚动窗口、缓存及输出。"""
from pathlib import Path
from itertools import chain
from functools import partial
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
import pandas as pd
from scipy.stats import yeojohnson

from CalcAlpha.baseline.data_utils import (
    ROOT, DATA_ROOT, load_signal, load_binary, load_stock_valid
)
from CalcAlpha.baseline.data_utils import save_factor


def row_quantiles(z, counts, winsor):
    """批量线性插值分位数，保留 NaN 筛选及原去极值口径。"""
    q = np.asarray(winsor, dtype=np.float64)
    if q.shape != (2,) or not np.all((q >= 0) & (q <= 1)):
        return np.nanquantile(z, winsor, axis=1, keepdims=True)
    ordered = np.sort(z, axis=1)
    pos = (counts[:, None] - 1) * q
    lo = np.floor(pos).astype(np.intp)
    hi = np.minimum(lo + 1, counts[:, None] - 1)
    a = np.take_along_axis(ordered, lo, axis=1)
    b = np.take_along_axis(ordered, hi, axis=1)
    frac = pos - lo
    diff = b - a
    return np.where(frac < .5, a + diff * frac,
                    b - diff * (1 - frac)).T[:, :, None]


def process_features(raw, universe, min_cov=.1,
                     winsor=(.01, .99), raw_y=None, compact=False, *, label_variant='zscore'):
    """共同截面筛选、因子覆盖率筛选、去极值及标准化。"""
    eligible = np.asarray(universe, dtype=bool).copy()
    if raw_y is not None:
        eligible &= (np.isfinite(raw_y) & np.isfinite(raw).any(axis=0))
    n = eligible.sum()
    x = np.full((raw.shape[0], n) if compact else raw.shape,
                np.nan, dtype=np.float32, order='F' if compact else 'C')
    if n < 2:
        return x, None, eligible

    # 因子筛选：只决定哪些因子参与 X
    z = np.asarray(raw[:, eligible], dtype=np.float32)
    finite = np.isfinite(z)
    count = finite.sum(axis=1)
    z[~finite] = np.nan
    del finite
    ids = np.flatnonzero((count >= 2) & (count >= min_cov * n))

    # X：沿股票截面去极值、标准化
    if len(ids):
        z = z[ids]
        lower, upper = (row_quantiles(z, count[ids], winsor) if compact else
                        np.nanquantile(z, winsor, axis=1, keepdims=True))
        np.clip(z, lower, upper, out=z)
        z -= np.nanmean(z, axis=1, keepdims=True)
        sd = np.nanstd(z, axis=1, keepdims=True)
        good = np.isfinite(sd[:, 0]) & (sd[:, 0] > 0)
        if compact:
            x[ids[good]] = z[good] / sd[good]
        else:
            x[np.ix_(ids[good], eligible)] = z[good] / sd[good]

    # Y：沿相同股票截面去极值、标准化
    y = None
    if raw_y is not None:
        y = np.array(raw_y[eligible], dtype=np.float64)
        np.clip(y, *np.quantile(y, winsor), out=y)
        y -= y.mean()
        sd = y.std()
        y = y / sd if np.isfinite(sd) and sd > 0 else None
        if y is not None and label_variant == 'yeojohnson':
            y = yeojohnson(y, lmbda=0.5)
            y -= y.mean()
            sd = y.std()
            y = y / sd if sd > 1e-8 else np.zeros_like(y)

    return x, y, eligible


def load_data(source=None, data_root=None):
    source = ROOT if source is None else Path(source)
    data_root = DATA_ROOT if data_root is None else Path(data_root)

    dates, ticks, signal = load_signal(source)
    T, F, N = signal.shape
    names = np.load(source/'factor_name.npy', allow_pickle=True)

    stock_valid = load_stock_valid(dates, ticks, data_root)

    returns = load_binary(source/'vwap_ret.bin', (T, N))

    if len(names) != F or stock_valid.shape != (T, N):
        raise ValueError('因子名称或股票池与 signal 维度不一致')
    return dates, ticks, signal, returns, stock_valid, names, data_root


def rolling_windows(T, train_days, valid_days, test_days, lag):
    """原窗口划分：Train -> gap -> Valid -> gap -> Test。"""
    if min(train_days, valid_days, test_days) < 1 or lag < 0:
        raise ValueError('窗口长度必须为正，lag 不得为负')
    history = train_days + valid_days + 2*lag
    if history >= T:
        raise ValueError('数据不足以构造首个滚动窗口')
    for ts in range(history, T, test_days):
        a = ts-history
        b = a+train_days
        c = b+lag
        d = c+valid_days
        yield a, b, c, d, ts, min(T, ts+test_days)


def prepare_day(t, signal, returns, stock_valid, encode, lag, min_cov, winsor, compact,
                *, label_variant='zscore'):
    x, y, eligible = process_features(
        signal[t], stock_valid[t], min_cov, winsor,
        raw_y=returns[t+lag], compact=compact, label_variant=label_variant
    )
    return t, None if y is None else encode(x if compact else x[:, eligible], y)


def rolling_cache(signal, returns, stock_valid, encode,
                  train_days, valid_days, test_days, lag, min_cov, winsor,
                  compact=False, prepare_workers=1, *, label_variant='zscore'):
    """滚动复用历史缓存，只并行计算新增截面。"""
    if prepare_workers < 1:
        raise ValueError('prepare_workers 必须为正整数')
    prepare = partial(prepare_day, signal=signal, returns=returns,
                      stock_valid=stock_valid, encode=encode, lag=lag,
                      min_cov=min_cov, winsor=winsor, compact=compact,
                      label_variant=label_variant)
    cache = {}
    executor = (ThreadPoolExecutor(max_workers=prepare_workers)
                if prepare_workers > 1 else nullcontext(None))
    with executor as pool:
        windows = iter(rolling_windows(len(signal), train_days, valid_days, test_days, lag))
        window = next(windows, None)
        pending = {}
        while window is not None:
            a, b, c, d, ts, te = window
            for t in list(cache):
                if t < a:
                    del cache[t]
            days = [t for t in chain(range(a, b), range(c, d)) if t not in cache]
            if compact and pool:
                jobs = [pending.pop(t) if t in pending else pool.submit(prepare, t) for t in days]
                cache.update(job.result() for job in jobs)
            else:
                cache.update(pool.map(prepare, days) if pool else map(prepare, days))
            window = next(windows, None)
            # 树模型训练时，后台处理下一窗口新增截面；不进入当前 cache。
            if compact and pool and window is not None:
                aa, bb, cc, dd, _, _ = window
                pending = {t: pool.submit(prepare, t)
                           for t in chain(range(aa, bb), range(cc, dd)) if t not in cache}
            yield a, b, c, d, ts, te, cache


def window_record(dates, a, b, c, d, ts, te):
    return dict(train_start=dates[a], train_end=dates[b-1],
                valid_start=dates[c], valid_end=dates[d-1],
                test_start=dates[ts], test_end=dates[te-1])


def save_output(name, dates, ticks, values, data_root,
                names, exposure, records, exposure_name, output_dir='.'):
    path = save_factor(name, dates, ticks, values, data_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_dict(
        exposure, orient='index', columns=names
    ).rename_axis('signal_date').to_csv(output/f'{name}_{exposure_name}.csv')
    pd.DataFrame(records).to_csv(output/f'{name}_validation.csv', index=False)
    return path
