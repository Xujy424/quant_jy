"""统一离线数据准备：signal、VWAP、industry、monitor -> 模型训练缓存。"""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


# ==================== 1. 输入数据与处理参数 ====================
ROOT = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk')

DATES_FILE = ROOT / 'factor_trade_dates.npy'
TICKS_FILE = ROOT / 'stock_tick.npy'
NAMES_FILE = ROOT / 'factor_name.npy'
SIGNAL_FILE = ROOT / 'signal.bin'
VWAP1_FILE = ROOT / 'vwap_ret.bin'
VWAP5_FILE = ROOT / 'vwap_ret_5.bin'
INDUSTRY_FILE = ROOT / 'industry_aligned.bin'
MONITOR_ZIP = ROOT / 'monitor.zip'          # 修改为原始 monitor 压缩包实际路径
MONITOR_DATES = ROOT / 'monitor_dates.npy' # 修改为 monitor 原始日期轴实际路径
UNIVERSE_FILE = None                       # 可选：[T,N] bool 股票池文件

SIGNAL_ZSCORE = True                        # 个股因子逐日截面标准化
SIGNAL_CLIP = 5.0                           # None 表示不截尾
STATE_TRAIN_END = '2020-12-31'              # 沿用原市场状态筛选截止日
STATE_WINDOW, STATE_MIN_PERIODS = 252, 60
STATE_CLIP, STATE_COVERAGE, STATE_MAX_GAP = 5.0, .95, 20

# 市场状态候选：25个原始指标 + 4个由指数点位构造的趋势指标
STATE_FIELDS = {
    'moneyflow': ['active_buy_ratio', 'amount_change', 'balance_change',
                  'etf_net_subscription_ratio', 'top_share', 'turnover'],
    'risk': ['average_correlation', 'cross_section_dispersion', 'downside_correlation',
             'downside_resonance', 'extreme_loss_ratio', 'limit_down_ratio',
             'negative_return_ratio', 'realized_volatility', 'rv_ratio', 'worst_rolling_loss'],
    'style': ['amount_share', 'beta_spread', 'growth_value_spread', 'new_high_low_share',
              'pb_return_spread', 'pe_return_spread', 'relative_return', 'rotation_speed', 'size_spread'],
}


def mmap(path, dtype, shape):
    """大文件只读映射；保留字节数检查，避免错误索引或精度导致静默错位。"""
    if path.stat().st_size != int(np.prod(shape)) * np.dtype(dtype).itemsize:
        raise ValueError(f'{path}: 文件大小与 {shape}, {dtype} 不匹配')
    return np.memmap(path, dtype=dtype, mode='r', shape=shape)


# ==================== 2. 各类数据处理 ====================
def process_index():
    """统一使用 signal 日期轴、原始股票轴和因子轴。"""
    dates = pd.to_datetime(np.load(DATES_FILE, allow_pickle=True).astype(str)).to_numpy(dtype='datetime64[D]')
    ticks = np.load(TICKS_FILE, allow_pickle=True).astype(str)
    names = np.load(NAMES_FILE, allow_pickle=True).astype(str)
    ids = np.flatnonzero(np.char.str_len(ticks) == 6)
    pv = np.flatnonzero(np.char.startswith(names, 'tick') | np.char.startswith(names, 'snap') | np.char.startswith(names, 'day'))
    fund = np.flatnonzero(np.char.startswith(names, 'fund') | np.char.startswith(names, 'con'))
    if not len(dates) or np.isnat(dates).any() or np.any(dates[1:] <= dates[:-1]):
        raise ValueError('因子日期轴必须有效且严格递增')
    if not all(map(len, (ids, pv, fund))) or len(np.unique(ticks[ids])) != len(ids) or len(np.unique(names)) != len(names):
        raise ValueError('股票或因子索引为空或重复')
    return dates, ticks, names, ids, pv, fund


def process_features(raw, universe=None):
    """单日 [F,N] -> [N,F+1]，最后一列为因子覆盖率。"""
    valid = np.isfinite(raw)
    if universe is not None:
        valid &= universe[None, :]
    x = np.where(valid, raw, 0).astype(np.float32, copy=False)
    if SIGNAL_ZSCORE:
        count = valid.sum(axis=1, keepdims=True).clip(min=1)
        mean = x.sum(axis=1, keepdims=True, dtype=np.float64) / count
        x = x.astype(np.float64) - mean
        x[~valid] = 0
        sd = np.sqrt(np.square(x).sum(axis=1, keepdims=True) / count)
        x = (x / np.maximum(sd, 1e-6)).astype(np.float32)
    if SIGNAL_CLIP is not None:
        np.clip(x, -SIGNAL_CLIP, SIGNAL_CLIP, out=x)
    result = np.empty((x.shape[1], x.shape[0] + 1), dtype='<f4')
    result[:, :-1], result[:, -1] = x.T, valid.mean(axis=0)
    return result, valid.any(axis=0)


def process_signal(signal, ids, pv, fund, universe, out):
    """按日期顺序处理，直接写入分域缓存 [T,N,F]，不加载完整大矩阵。"""
    t, n = len(signal), len(ids)
    pv_valid, fund_valid = np.empty((t, n), bool), np.empty((t, n), bool)
    with (out / 'pv.bin').open('wb') as a, (out / 'fund.bin').open('wb') as b:
        for day in range(t):
            u = None if universe is None else universe[day, ids]
            x, pv_valid[day] = process_features(signal[day][np.ix_(pv, ids)], u)
            x.tofile(a)
            x, fund_valid[day] = process_features(signal[day][np.ix_(fund, ids)], u)
            x.tofile(b)
            if day == 0 or (day + 1) % 100 == 0 or day + 1 == t:
                print(f'signal: {day+1}/{t}', flush=True)
    return pv_valid, fund_valid


def process_vwap(ret, ids, horizon):
    """原始 ret 已是远期收益；T+1 对齐后逐日截面标准化，缺失保留 NaN。"""
    t = len(ret)
    label = np.full((t, len(ids)), np.nan, dtype=np.float32)
    # ret[t+1] 对应 T+1 买入、T+1+horizon 卖出；末端无完整收益的日期留空。
    for day in range(max(0, t - horizon - 1)):
        y = ret[day + 1, ids].astype(np.float64, copy=False)
        valid = np.isfinite(y)
        if not valid.any():
            continue
        x = y[valid]
        x = x - x.mean()
        std = np.sqrt(np.mean(x ** 2))
        label[day, valid] = x / std if std > 0 else 0.0
    return label


def process_monitor(dates):
    """仅用历史数据滚动标准化，最终保存 T-1 状态。"""
    md = np.load(MONITOR_DATES, allow_pickle=True).astype('datetime64[D]')
    k = np.count_nonzero(~np.isnat(md))
    if np.isnat(md[:k]).any() or (~np.isnat(md[k:])).any() or np.any(md[1:k] <= md[:k-1]):
        raise ValueError('monitor 日期轴必须严格递增，NaT 只能出现在末尾')
    # 精确对齐原始监控日期；不能直接按行号截取或猜测偏移。
    ix = np.searchsorted(md[:k], dates)
    if np.any(ix >= k) or np.any(ix == 0) or np.any(md[ix] != dates):
        raise ValueError('monitor 日期无法精确匹配或缺少上一交易日')

    fields = [f'{g}/{name}' for g, names in STATE_FIELDS.items() for name in names]
    with ZipFile(MONITOR_ZIP) as z:
        paths = {'/'.join(p.split('/')[-2:])[:-4]: p for p in z.namelist() if p.endswith('.bin')}
        raw = {key: np.frombuffer(z.read(paths[key]), dtype='<f4') for key in fields + ['style/index_level']}
    if any(len(x) != len(md) for x in raw.values()):
        raise ValueError('monitor 指标长度与原始日期轴不匹配')
    df = pd.DataFrame({key: raw[key][:k] for key in fields}).replace([np.inf, -np.inf], np.nan)
    price = pd.Series(raw['style/index_level'][:k]).replace([np.inf, -np.inf], np.nan)
    price = price.where(price > 0)
    for h in (5, 20, 60):
        df[f'trend/index_ret_{h}'] = price / price.shift(h) - 1
    df['trend/index_drawdown_60'] = price / price.rolling(60, min_periods=60).max() - 1
    df = df.replace([np.inf, -np.inf], np.nan)

    # 先使用完整历史标准化，再截取因子日期；均值和方差不含当日。
    hist = df.shift(1).rolling(STATE_WINDOW, min_periods=STATE_MIN_PERIODS)
    z = ((df - hist.mean()) / hist.std(ddof=0).where(lambda x: x > 1e-10)).clip(-STATE_CLIP, STATE_CLIP)
    a, b = z.iloc[ix].reset_index(drop=True), z.iloc[ix-1].reset_index(drop=True)
    train = dates <= np.datetime64(STATE_TRAIN_END)
    if not train.any():
        raise ValueError('市场状态筛选区间没有训练数据')

    # 两种滞后版本都必须通过训练期覆盖率与连续缺失筛选。
    def gap(s):
        m = s.isna()
        return m.groupby((~m).cumsum()).sum().max()

    a_train, b_train = a.loc[train], b.loc[train]
    keep = ((a_train.notna().mean() >= STATE_COVERAGE) & (b_train.notna().mean() >= STATE_COVERAGE)
            & (a_train.apply(gap) <= STATE_MAX_GAP) & (b_train.apply(gap) <= STATE_MAX_GAP))
    names = a.columns[keep].to_numpy(dtype=str)
    if not len(names):
        raise ValueError('没有市场状态指标通过训练期筛选')
    return b[names].fillna(0).to_numpy(dtype=np.float32), names


# ==================== 3. 输出目录与执行入口 ====================
OUTPUT = ROOT / 'prepared_label_zscore'  # 新目录，不覆盖已有缓存


def main():
    dates, ticks, names, ids, pv, fund = process_index()
    t, f, n = len(dates), len(names), len(ticks)
    signal = mmap(SIGNAL_FILE, '<f4', (t, f, n))
    ret1 = mmap(VWAP1_FILE, '<f8', (t, n))
    ret5 = mmap(VWAP5_FILE, '<f8', (t, n))
    industry = mmap(INDUSTRY_FILE, '<i4', (t, n))[:, ids]
    industry[industry < 0] = -1
    universe = None if UNIVERSE_FILE is None else np.load(UNIVERSE_FILE, mmap_mode='r')
    if universe is not None and (universe.shape != (t, n) or universe.dtype != bool):
        raise ValueError('股票池必须为原始 [T,N] bool')

    state, state_names = process_monitor(dates)
    label1, label5 = process_vwap(ret1, ids, 1), process_vwap(ret5, ids, 5)

    # 大矩阵按日期连续写入；所有索引、标签和状态统一保存。
    OUTPUT.mkdir(parents=True, exist_ok=False)
    pv_valid, fund_valid = process_signal(signal, ids, pv, fund, universe, OUTPUT)
    arrays = {
        'dates': dates, 'ticks': ticks, 'stock_ids': ids,
        'pv_names': names[pv], 'fund_names': names[fund], 'state_names': state_names,
        'pv_valid': pv_valid, 'fund_valid': fund_valid, 'active': pv_valid | fund_valid,
        'label': label1, 'label_5d': label5, 'industry': industry, 'state': state,
    }
    for name, x in arrays.items():
        np.save(OUTPUT / f'{name}.npy', x)

    # 单一元数据文件，最后写入；收益标签仅平移及截面 Z-score。
    meta = {
        'version': 3, 'shape': [t, len(ids), len(pv)+1, len(fund)+1],
        'zscore': SIGNAL_ZSCORE, 'clip': SIGNAL_CLIP,
        'labels': {
            str(h): {'horizon': h, 'execution_lag': 1,
                     'label': f'VWAP[t+{h+1}]/VWAP[t+1]-1',
                     'label_source': str(path), 'shape': [t, len(ids)],
                     'normalization': 'cross_section_zscore', 'ddof': 0}
            for h, path in [(1, VWAP1_FILE), (5, VWAP5_FILE)]
        },
        'state': {'dim': len(state_names), 'lag': 1, 'train_end': STATE_TRAIN_END,
                  'rolling_window': STATE_WINDOW, 'min_periods': STATE_MIN_PERIODS,
                  'clip': STATE_CLIP, 'coverage_threshold': STATE_COVERAGE,
                  'max_gap': STATE_MAX_GAP},
        'excluded_factors': np.delete(names, np.r_[pv, fund]).tolist(),
    }
    (OUTPUT / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'完成: {OUTPUT}; signal={meta["shape"]}; state={state.shape}', flush=True)


if __name__ == '__main__':
    main()
