"""统一离线数据准备：signal、VWAP、industry、monitor -> 模型训练缓存。"""
import json
from pathlib import Path
from numpy.lib.format import open_memmap

import numpy as np
import pandas as pd


# ==================== 1. 输入数据与处理参数 ====================
ROOT = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk')
LOCAL_ROOT = Path('/data/shanghai/xujiayi/workflow/data/')

DATES_FILE = ROOT / 'factor_trade_dates.npy'
TICKS_FILE = ROOT / 'stock_tick.npy'
NAMES_FILE = ROOT / 'factor_name.npy'
SIGNAL_FILE = ROOT / 'signal.bin'
VWAP1_FILE = ROOT / 'vwap_ret.bin'
VWAP5_FILE = ROOT / 'vwap_ret_5.bin'
# Industry 与 Monitor 共用 local 原始日期轴，行业另有 local 股票轴。
LOCAL_DATES = LOCAL_ROOT / 'axis' / 'dates.npy'
LOCAL_TICKS = LOCAL_ROOT / 'axis' / 'stock_ticks.npy'
INDUSTRY_FILE = LOCAL_ROOT / 'stock' / 'industry' / 'industry.bin'
INDUSTRY_DTYPE = '<f4'                     # 原始行业编码 float32
MONITOR_ROOT = LOCAL_ROOT / 'median_variables' / 'monitor'
UNIVERSE_FILE = None                       # 可选：[T,N] bool 股票池文件

SIGNAL_ZSCORE = True                        # 个股因子逐日截面标准化
SIGNAL_SOFT_CLIP = 5.0                      # Z-score 后软压缩；None 表示不处理
SOFT_CLIP_SCALE = 1.0                       # 尾部压缩尺度，越小压缩越强
STATE_TRAIN_END = '2019-12-31'              # 固定在首次滚动训练结束前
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
def load_dates(path):
    """读取原始日期轴，允许尾部预留空位；保留原始长度。"""
    raw = np.char.strip(np.load(path, allow_pickle=True).astype(str))
    empty = np.isin(np.char.lower(raw), ['', 'nat', 'nan', 'none', '0', '00000000'])
    raw = np.where(empty, 'NaT', raw)
    dates = pd.to_datetime(raw, errors='raise').to_numpy(dtype='datetime64[D]')
    k = np.count_nonzero(~np.isnat(dates))
    if not k or np.isnat(dates[:k]).any() or np.any(dates[1:k] <= dates[:k-1]):
        raise ValueError(f'{path}: 日期必须严格递增，空位只能位于末尾')
    return dates


def load_ticks(path):
    """返回原始股票轴及有效六位股票代码的原始列索引。"""
    ticks = np.char.strip(np.load(path, allow_pickle=True).astype(str))
    ids = np.flatnonzero([len(x) == 6 and x.isascii() and x.isdigit() and x != '000000'
                          for x in ticks])
    if not len(ids) or len(np.unique(ticks[ids])) != len(ids):
        raise ValueError(f'{path}: 有效股票代码为空或重复')
    return ticks, ids


def process_index():
    """读取原始轴，保留 mmap 所需尺寸及有效股票位置。"""
    dates = load_dates(DATES_FILE)
    ticks, ids = load_ticks(TICKS_FILE)
    names = np.load(NAMES_FILE, allow_pickle=True).astype(str)
    pv = np.flatnonzero(np.char.startswith(names, 'tick') | np.char.startswith(names, 'snap') | np.char.startswith(names, 'day'))
    fund = np.flatnonzero(np.char.startswith(names, 'fund') | np.char.startswith(names, 'con'))
    if not all(map(len, (pv, fund))) or len(np.unique(names)) != len(names):
        raise ValueError('因子索引为空或重复')
    return dates, ticks, names, ids, pv, fund


def soft_clip(x, threshold, scale=1.0):
    """原地软压缩尾部；阈值以内保持不变，NaN 保留，避免全矩阵 log 运算。"""
    if threshold is not None:
        mask = np.abs(x) > threshold
        tail = x[mask]
        x[mask] = np.copysign(
            threshold + scale * np.log1p((np.abs(tail) - threshold) / scale), tail
        )
    return x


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
    soft_clip(x, SIGNAL_SOFT_CLIP, SOFT_CLIP_SCALE)
    result = np.empty((x.shape[1], x.shape[0] + 1), dtype='<f4')
    result[:, :-1], result[:, -1] = x.T, valid.mean(axis=0)
    return result, valid.any(axis=0)


def process_signal(signal, ids, domains, universe, out):
    """按日连续写 NPY；不展开滑动窗口，不把全量因子放进 RAM。"""
    t, n = len(signal), len(ids)
    active = np.zeros((t, n), dtype=bool)
    arrays = {name: open_memmap(out / f'{name}.npy', mode='w+', dtype=np.float32,
                                shape=(t, n, len(cols) + 1))
              for name, cols in domains.items()}
    masks = {name: np.empty((t, n), dtype=bool) for name in domains}
    for day in range(t):
        u = None if universe is None else universe[day, ids]
        raw = signal[day]
        for name, cols in domains.items():
            arrays[name][day], masks[name][day] = process_features(raw[np.ix_(cols, ids)], u)
            active[day] |= masks[name][day]
        if (day + 1) % 200 == 0 or day + 1 == t:
            print(f'signal: {day+1}/{t}', flush=True)
    for name, x in arrays.items():
        x.flush()
        np.save(out / f'{name}_valid.npy', masks[name])
    np.save(out / 'active.npy', active)
    return active


def process_vwap(ret, ids, horizon, active):
    """T+1 对齐；信号日有效股票池内截面标准化，不截尾。"""
    t = len(ret)
    label = np.full((t, len(ids)), np.nan, dtype=np.float32)
    for day in range(max(0, t - horizon - 1)):
        y = ret[day + 1, ids].astype(np.float64, copy=False)
        # 正价格 VWAP 简单收益必须大于 -100%；无效标签不参与训练。
        valid = active[day] & np.isfinite(y) & (y > -1.0)
        if valid.sum() < 2:
            continue
        x = y[valid]
        x = x - x[0]  # 避免常数截面由舍入误差产生非零方差
        x -= x.mean()
        std = np.sqrt(np.mean(x ** 2))
        # 无截面差异的日期不提供选股监督，保留 NaN。
        if std > 0 and np.isfinite(std):
            label[day, valid] = x / std
    return label


def align_local_dates(dates):
    """local 有效日期精确映射到 Signal 日期；原始尾部预留 NaT 不参与匹配。"""
    local = load_dates(LOCAL_DATES)
    k = np.count_nonzero(~np.isnat(local))
    ix = pd.Index(local[:k]).get_indexer(dates)
    if np.any(ix < 0):
        raise ValueError(f'local 缺少 Signal 日期: {dates[ix < 0][:5]}')
    return local, k, ix


def process_industry(ticks, ids, local_dates, date_idx):
    """原始 local [T,N] -> Signal [T,N_selected]；按日期及股票代码精确匹配。"""
    local_ticks, src = load_ticks(LOCAL_TICKS)
    index = pd.Index(local_ticks[src])
    pos = index.get_indexer(np.char.strip(ticks[ids]))
    matched = pos >= 0
    if not matched.any():
        raise ValueError('Industry 与 Signal 没有匹配的股票代码')
    cols = src[pos[matched]]
    raw = mmap(INDUSTRY_FILE, INDUSTRY_DTYPE, (len(local_dates), len(local_ticks)))
    industry = np.full((len(date_idx), len(ids)), -1, dtype=np.int32)
    dst = np.flatnonzero(matched)
    for day, row in enumerate(date_idx):
        x = raw[row, cols]
        ok = np.isfinite(x) & (x >= 0)
        values = x[ok].astype(np.float64)
        if np.any(values != np.floor(values)) or np.any(values > np.iinfo(np.int32).max):
            raise ValueError('原始行业码不是 int32 范围内整数，请核实 INDUSTRY_DTYPE')
        industry[day, dst[ok]] = values.astype(np.int32)
    if not np.any(industry >= 0):
        raise ValueError('对齐后无有效行业编码，请核实原始数据')
    return industry


def process_monitor(dates, local_dates, k, date_idx):
    """在完整 local 历史上标准化，按 Signal 日期取 T 日市场状态。"""
    fields = [f'{g}/{name}' for g, names in STATE_FIELDS.items() for name in names]
    raw = {key: mmap(MONITOR_ROOT / f'{key}.bin', '<f4', (len(local_dates),))
           for key in fields + ['style/index_level']}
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
    state = z.iloc[date_idx].reset_index(drop=True)
    train = dates <= np.datetime64(STATE_TRAIN_END)
    if not train.any():
        raise ValueError('市场状态筛选区间没有训练数据')

    # 仅对实际使用的同日状态筛选训练期覆盖率与连续缺失。
    def gap(s):
        m = s.isna()
        return m.groupby((~m).cumsum()).sum().max()

    state_train = state.loc[train]
    keep = ((state_train.notna().mean() >= STATE_COVERAGE)
            & (state_train.apply(gap) <= STATE_MAX_GAP))
    names = state.columns[keep].to_numpy(dtype=str)
    if not len(names):
        raise ValueError('没有市场状态指标通过训练期筛选')
    return state[names].fillna(0).to_numpy(dtype=np.float32), names


# ==================== 3. 输出目录与执行入口 ====================
OUTPUT = ROOT / 'prepared_flat_compact'


def main():
    raw_dates, ticks, names, ids, pv, fund = process_index()
    t, f, n = len(raw_dates), len(names), len(ticks)
    dates = raw_dates[~np.isnat(raw_dates)]
    k_signal = len(dates)
    # 原始 BIN 按完整轴映射，只读取有效日期；股票按原始列索引筛选。
    signal = mmap(SIGNAL_FILE, '<f4', (t, f, n))[:k_signal]
    print(f'日期: {t} -> {k_signal}; 股票: {n} -> {len(ids)}', flush=True)
    local_dates, k, date_idx = align_local_dates(dates)
    industry = process_industry(ticks, ids, local_dates, date_idx)
    universe = None if UNIVERSE_FILE is None else np.load(UNIVERSE_FILE, mmap_mode='r')
    if universe is not None and (universe.shape != (t, n) or universe.dtype != bool):
        raise ValueError('股票池必须为原始 [T,N] bool')
    state, state_names = process_monitor(dates, local_dates, k, date_idx)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    domains = {'pv': pv, 'fund': fund}
    active = process_signal(signal, ids, domains,
                            None if universe is None else universe[:k_signal], OUTPUT)
    for name, x in dict(dates=dates, ticks=ticks[ids], stock_ids=np.arange(len(ids), dtype=np.int64),
                        industry=industry, state=state).items():
        np.save(OUTPUT / f'{name}.npy', x)
    labels = {}
    for h, path in {1: VWAP1_FILE, 5: VWAP5_FILE}.items():
        file = f'label_{h}d.npy'
        np.save(OUTPUT / file, process_vwap(mmap(path, '<f8', (t, n))[:k_signal], ids, h, active))
        labels[str(h)] = {'file': file, 'normalization': 'cross_section_zscore',
                          'execution_lag': 1, 'source': str(path),
                          'universe': 'signal_day_active', 'soft_clip': None,
                          'invalid_return': 'nonfinite_or_le_minus_one'}
    # 元数据最后写入，作为完整缓存的发布标记；NPY 自带 shape/dtype。
    meta = {
        'features': {
            **{name: {'file': f'{name}.npy', 'scope': 'stock',
                      'names': names[cols].tolist() + ['coverage'],
                      'processing': {'zscore': SIGNAL_ZSCORE, 'soft_clip': SIGNAL_SOFT_CLIP,
                                     'soft_clip_scale': SOFT_CLIP_SCALE}}
               for name, cols in domains.items()},
            'industry': {'file': 'industry.npy', 'scope': 'stock',
                         'source': str(INDUSTRY_FILE),
                         'processing': {'missing': -1, 'alignment': 'signal_date_and_tick'}},
            'state': {'file': 'state.npy', 'scope': 'market',
                      'names': state_names.tolist(), 'fit_end': STATE_TRAIN_END,
                      'source': str(MONITOR_ROOT),
                      'processing': {'lag': 0, 'window': STATE_WINDOW,
                                     'min_periods': STATE_MIN_PERIODS, 'clip': STATE_CLIP,
                                     'coverage': STATE_COVERAGE, 'max_gap': STATE_MAX_GAP}}
        },
        'labels': labels,
        'masks': {
            'active': {'file': 'active.npy', 'scope': 'stock'},
            **{name: {'file': f'{name}_valid.npy', 'scope': 'stock'} for name in domains}
        }
    }
    (OUTPUT / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'完成: {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()