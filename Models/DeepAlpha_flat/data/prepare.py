"""离线准备：统一索引、特征、标签、掩码与截面分组。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap


# 路径与参数
LOCAL_ROOT = Path('/data/shanghai/xujiayi/workflow/data/')
ROOT = LOCAL_ROOT / 'stock/model_input/sjk'
DATES_FILE = ROOT / 'factor_trade_dates.npy'
TICKS_FILE = ROOT / 'stock_tick.npy'
NAMES_FILE = ROOT / 'factor_name.npy'
SIGNAL_FILE = ROOT / 'signal.bin'
VWAP1_FILE, VWAP5_FILE = ROOT / 'vwap_ret.bin', ROOT / 'vwap_ret_5.bin'
LOCAL_DATES, LOCAL_TICKS = LOCAL_ROOT / 'axis/dates.npy', LOCAL_ROOT / 'axis/stock_ticks.npy'
INDUSTRY_FILE = LOCAL_ROOT / 'stock/industry/industry.bin'
INDUSTRY_DTYPE = '<f4'
MONITOR_ROOT = LOCAL_ROOT / 'median_variables/monitor'
UNIVERSE_FILE = None  # 可选原始 [T,N] bool 股票池
OUTPUT = ROOT / 'transformer_gat_marketstate_prepared'

SIGNAL_ZSCORE, SIGNAL_SOFT_CLIP, SOFT_CLIP_SCALE = True, 5.0, 1.0
STATE_TRAIN_END = '2019-12-31'
STATE_WINDOW, STATE_MIN_PERIODS = 252, 60
STATE_CLIP, STATE_COVERAGE, STATE_MAX_GAP = 5.0, .95, 20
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
    """按原始轴映射，避免错误尺寸造成静默错位。"""
    if path.stat().st_size != np.prod(shape) * np.dtype(dtype).itemsize:
        raise ValueError(f'{path}: 文件大小与 {shape}, {dtype} 不匹配')
    return np.memmap(path, dtype=dtype, mode='r', shape=shape)


def load_dates(path):
    """保留原始日期轴长度；空位只能位于末尾。"""
    raw = np.char.strip(np.load(path, allow_pickle=True).astype(str))
    empty = np.isin(np.char.lower(raw), ['', 'nat', 'nan', 'none', '0', '00000000'])
    dates = pd.to_datetime(np.where(empty, 'NaT', raw)).to_numpy(dtype='datetime64[D]')
    n = np.count_nonzero(~np.isnat(dates))
    if not n or np.isnat(dates[:n]).any() or np.any(dates[1:n] <= dates[:n-1]):
        raise ValueError(f'{path}: 日期必须严格递增，空位只能在末尾')
    return dates


def load_ticks(path):
    ticks = np.char.strip(np.load(path, allow_pickle=True).astype(str))
    ids = np.flatnonzero([len(x) == 6 and x.isascii() and x.isdigit() and x != '000000' for x in ticks])
    if not len(ids) or len(np.unique(ticks[ids])) != len(ids):
        raise ValueError(f'{path}: 有效股票代码为空或重复')
    return ticks, ids


def process_index():
    dates = load_dates(DATES_FILE)
    ticks, ids = load_ticks(TICKS_FILE)
    names = np.load(NAMES_FILE, allow_pickle=True).astype(str)
    domains = {name: np.flatnonzero([x.startswith(prefix) for x in names])
               for name, prefix in {'pv': ('tick', 'snap', 'day'), 'fund': ('fund', 'con')}.items()}
    if not all(map(len, domains.values())) or len(np.unique(names)) != len(names):
        raise ValueError('因子索引为空或重复')
    return dates, ticks, names, ids, domains


def soft_clip(x, threshold, scale=1.0):
    if threshold is not None:
        mask = np.abs(x) > threshold
        tail = x[mask]
        x[mask] = np.copysign(threshold + scale * np.log1p((np.abs(tail) - threshold) / scale), tail)
    return x


def process_features(raw, universe=None):
    """[F,N] -> [N,F+1]：截面标准化、软截尾、填0及覆盖率。"""
    valid = np.isfinite(raw)
    if universe is not None:
        valid &= universe[None, :]
    x = np.where(valid, raw, 0).astype(np.float32, copy=False)
    if SIGNAL_ZSCORE:
        count = valid.sum(axis=1, keepdims=True).clip(min=1)
        x = x.astype(np.float64) - x.sum(axis=1, keepdims=True, dtype=np.float64) / count
        x[~valid] = 0
        sd = np.sqrt(np.square(x).sum(axis=1, keepdims=True) / count)
        x = (x / np.maximum(sd, 1e-6)).astype(np.float32)
    soft_clip(x, SIGNAL_SOFT_CLIP, SOFT_CLIP_SCALE)
    result = np.empty((x.shape[1], x.shape[0] + 1), dtype=np.float32)
    result[:, :-1], result[:, -1] = x.T, valid.mean(axis=0)
    return result, valid.any(axis=0)


def mask_file(name):
    return 'active.npy' if name == 'active' else f'{name}_valid.npy'


def process_signal(signal, ids, domains, universe, out):
    """逐日写入密集特征；统一返回各域 Valid 与 Active 掩码。"""
    shape = (len(signal), len(ids))
    arrays = {name: open_memmap(out / f'{name}.npy', mode='w+', dtype=np.float32,
                                shape=(*shape, len(cols) + 1))
              for name, cols in domains.items()}
    masks = {name: np.empty(shape, dtype=bool) for name in domains}
    for day, raw in enumerate(signal):
        u = None if universe is None else universe[day, ids]
        for name, cols in domains.items():
            arrays[name][day], masks[name][day] = process_features(raw[np.ix_(cols, ids)], u)
        if (day + 1) % 200 == 0 or day + 1 == len(signal):
            print(f'signal: {day+1}/{len(signal)}', flush=True)
    masks['active'] = np.logical_or.reduce(list(masks.values()))
    for x in arrays.values():
        x.flush()
    for name, mask in masks.items():
        np.save(out / mask_file(name), mask)
    return masks


def process_vwap(ret, ids, horizon, active):
    """T+1 对齐，信号日股票池内截面标准化；无效及常数截面保留 NaN。"""
    label = np.full(active.shape, np.nan, dtype=np.float32)
    for day in range(max(0, len(ret) - horizon - 1)):
        y = ret[day + 1, ids]
        valid = active[day] & np.isfinite(y) & (y > -1)
        if valid.sum() < 2:
            continue
        x = y[valid].astype(np.float64)
        x -= x[0]
        x -= x.mean()
        sd = np.sqrt(np.mean(x ** 2))
        if 0 < sd < np.inf:
            label[day, valid] = x / sd
    return label


def align_local_dates(dates):
    local = load_dates(LOCAL_DATES)
    n = np.count_nonzero(~np.isnat(local))
    rows = pd.Index(local[:n]).get_indexer(dates)
    if (rows < 0).any():
        raise ValueError(f'local 缺少 Signal 日期: {dates[rows < 0][:5]}')
    return local, n, rows


def process_industry(ticks, ids, local_dates, date_idx):
    """按日期与股票代码匹配；保留 0 编码，缺失为 -1。"""
    local_ticks, src = load_ticks(LOCAL_TICKS)
    pos = pd.Index(local_ticks[src]).get_indexer(ticks[ids])
    matched = pos >= 0
    raw = mmap(INDUSTRY_FILE, INDUSTRY_DTYPE, (len(local_dates), len(local_ticks)))
    industry = np.full((len(date_idx), len(ids)), -1, dtype=np.int32)
    cols, dst = src[pos[matched]], np.flatnonzero(matched)
    for day, row in enumerate(date_idx):
        x = raw[row, cols]
        ok = np.isfinite(x) & (x >= 0)
        v = x[ok].astype(np.float64)
        if np.any(v != np.floor(v)) or np.any(v > np.iinfo(np.int32).max):
            raise ValueError('行业码不是 int32 范围内整数，请核实原始 dtype')
        industry[day, dst[ok]] = v.astype(np.int32)
    if not np.any(industry >= 0):
        raise ValueError('行业对齐后无有效编码')
    return industry


def process_monitor(dates, local_dates, k, date_idx):
    """完整 local 历史滚动标准化，按 Signal 同日对齐及训练期筛选。"""
    fields = [f'{group}/{name}' for group, names in STATE_FIELDS.items() for name in names]
    def read(name):
        return mmap(MONITOR_ROOT / f'{name}.bin', '<f4', (len(local_dates),))[:k]

    df = pd.DataFrame({name: read(name) for name in fields})
    price = pd.Series(read('style/index_level')).replace([np.inf, -np.inf], np.nan)
    price = price.where(price > 0)
    for h in (5, 20, 60):
        df[f'trend/index_ret_{h}'] = price / price.shift(h) - 1
    df['trend/index_drawdown_60'] = price / price.rolling(60, min_periods=60).max() - 1
    df = df.replace([np.inf, -np.inf], np.nan)
    hist = df.shift(1).rolling(STATE_WINDOW, min_periods=STATE_MIN_PERIODS)
    z = ((df - hist.mean()) / hist.std(ddof=0).where(lambda x: x > 1e-10)).clip(-STATE_CLIP, STATE_CLIP)
    state = z.iloc[date_idx].reset_index(drop=True)
    train = state.loc[dates <= np.datetime64(STATE_TRAIN_END)]
    if train.empty:
        raise ValueError('市场状态筛选区间为空')

    def gap(s):
        m = s.isna()
        return m.groupby((~m).cumsum()).sum().max()

    keep = (train.notna().mean() >= STATE_COVERAGE) & (train.apply(gap) <= STATE_MAX_GAP)
    names = state.columns[keep].to_numpy(dtype=str)
    if not len(names):
        raise ValueError('没有市场状态指标通过筛选')
    return state[names].fillna(0).to_numpy(dtype=np.float32), names


def save_groups(out, name, categories, active, valid):
    """CSR 式分组：节点索引相对于每日 active 截面。"""
    indices, group_ptr, day_ptr = [], [0], [0]
    for codes, pool, mask in zip(categories, active, valid, strict=True):
        codes, mask = codes[pool], mask[pool]
        nodes = np.flatnonzero((codes >= 0) & mask)
        nodes = nodes[np.argsort(codes[nodes], kind='stable')]
        if nodes.size:  # 用差分判断行业变化位置
            cuts = np.r_[np.flatnonzero(np.diff(codes[nodes])) + 1, len(nodes)]
            indices.append(nodes)
            group_ptr.extend(group_ptr[-1] + cuts)
        day_ptr.append(len(group_ptr) - 1)
    for part, x in {'indices': np.concatenate(indices) if indices else [],
                    'group_ptr': group_ptr, 'day_ptr': day_ptr}.items():
        np.save(out / f'{name}_{part}.npy', np.asarray(x, dtype=np.int64))


def main():
    # ==================== 1. 公共索引与股票池 ====================
    raw_dates, ticks, names, ids, domains = process_index()
    t, f, n = len(raw_dates), len(names), len(ticks)
    dates = raw_dates[~np.isnat(raw_dates)]
    local_dates, k, date_idx = align_local_dates(dates)

    universe = None if UNIVERSE_FILE is None else np.load(
        UNIVERSE_FILE, mmap_mode='r'
    )
    if universe is not None and (
        universe.shape != (t, n) or universe.dtype != bool
    ):
        raise ValueError('股票池必须为原始 [T,N] bool')

    OUTPUT.mkdir(parents=True, exist_ok=False)

    # 保存紧凑索引
    for name, x in dict(
        dates=dates,
        ticks=ticks[ids],
        stock_ids=np.arange(len(ids), dtype=np.int64)
    ).items():
        np.save(OUTPUT / f'{name}.npy', x)

    # 初始化三类数据描述
    features, labels, mask_specs = {}, {}, {}

    def spec(name, scope='stock', **kwargs):
        return dict(file=f'{name}.npy', scope=scope, **kwargs)

    # ==================== 2. Signal 特征 ====================
    # 逐日截面标准化、软截尾、缺失填充及覆盖率
    signal = mmap(SIGNAL_FILE, '<f4', (t, f, n))[:len(dates)]
    masks = process_signal(signal, ids, domains, universe, OUTPUT)

    for name, cols in domains.items():
        features[name] = spec(
            name,
            names=names[cols].tolist() + ['coverage'],
            processing=dict(
                zscore=SIGNAL_ZSCORE,
                soft_clip=SIGNAL_SOFT_CLIP,
                soft_clip_scale=SOFT_CLIP_SCALE
            )
        )

    # ==================== 3. Industry 行业特征 ====================
    # 按 Signal 日期及股票代码对齐行业编码
    industry = process_industry(ticks, ids, local_dates, date_idx)
    np.save(OUTPUT / 'industry.npy', industry)

    features['industry'] = spec(
        'industry',
        source=str(INDUSTRY_FILE),
        processing=dict(
            missing=-1,
            alignment='signal_date_and_tick'
        )
    )

    # 提前生成基本面有效股票的行业分组，节点对应 Active 截面
    group_name = 'industry_fund_groups'
    save_groups(
        OUTPUT, group_name,
        industry, masks['active'], masks['fund']
    )

    features[group_name] = dict(
        file=group_name,
        scope='cross_section',
        layout='groups',
        processing=dict(
            category='industry',
            valid='fund',
            index='active_relative'
        )
    )

    # ==================== 4. Monitor 市场状态 ====================
    # 使用历史滚动统计量标准化，并在训练期筛选有效指标
    state, state_names = process_monitor(
        dates, local_dates, k, date_idx
    )
    np.save(OUTPUT / 'state.npy', state)

    features['state'] = spec(
        'state',
        scope='market',
        names=state_names.tolist(),
        fit_end=STATE_TRAIN_END,
        source=str(MONITOR_ROOT),
        processing=dict(
            lag=0,
            window=STATE_WINDOW,
            min_periods=STATE_MIN_PERIODS,
            clip=STATE_CLIP,
            coverage=STATE_COVERAGE,
            max_gap=STATE_MAX_GAP
        )
    )

    # ==================== 5. VWAP 收益标签 ====================
    # T+1 成交对齐，在信号日 Active 股票池内截面标准化
    for h, path in {1: VWAP1_FILE, 5: VWAP5_FILE}.items():
        ret = mmap(path, '<f8', (t, n))[:len(dates)]
        label = process_vwap(ret, ids, h, masks['active'])

        file = f'label_{h}d.npy'
        np.save(OUTPUT / file, label)

        labels[str(h)] = dict(
            file=file,
            execution_lag=1,
            normalization='cross_section_zscore',
            source=str(path),
            universe='signal_day_active',
            soft_clip=None,
            invalid_return='nonfinite_or_le_minus_one'
        )

    # ==================== 6. Mask 有效性掩码 ====================
    # 各特征域 Valid 与公共股票池 Active 已在 Signal 阶段保存
    mask_specs = {
        name: dict(file=mask_file(name), scope='stock')
        for name in masks
    }

    # 当前 Active = PV | Fund，联合 Valid 复用 Active 文件
    mask_specs['pv_fund'] = dict(
        **mask_specs['active'],
        processing=dict(
            operation='or',
            inputs=['pv', 'fund']
        )
    )

    # ==================== 7. Metadata 数据描述 ====================
    # 所有数据生成完成后，统一发布 Metadata
    meta = dict(
        features=features,
        labels=labels,
        masks=mask_specs
    )

    (OUTPUT / 'metadata.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )
    print(f'完成: {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()