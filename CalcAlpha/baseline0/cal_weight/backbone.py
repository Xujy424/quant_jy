"""线性/树模型共用流程：数据、截面、滚动窗口、缓存及输出。"""
from pathlib import Path
from itertools import chain
import numpy as np
import pandas as pd

from CalcAlpha.baseline.data_utils import (
    ROOT, DATA_ROOT, load_signal, load_binary, load_stock_valid
)
from CalcAlpha.baseline.data_utils import save_factor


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


def rolling_cache(signal, returns, stock_valid, encode,
                  train_days, valid_days, test_days, lag, min_cov, winsor):
    """仅处理当前窗口所需的历史标签；encode 决定缓存数据的表示。"""
    cache = {}
    for a, b, c, d, ts, te in rolling_windows(
        len(signal), train_days, valid_days, test_days, lag):
        for t in list(cache):
            if t < a:
                del cache[t]
        for t in chain(range(a, b), range(c, d)):
            if t not in cache:
                x, y, eligible = process_features(
                    signal[t], stock_valid[t], min_cov, winsor,
                    raw_y=returns[t+lag]
                )
                cache[t] = None if y is None else encode(x[:, eligible], y)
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
