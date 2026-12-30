"""离线准备：统一索引、特征、标签、掩码与截面分组。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from CalcAlpha.baseline.cal_weight.backbone import process_features as baseline_features
from CalcAlpha.baseline.data_utils import load_binary, load_stock_valid
from SingleFactorTest.base.factorbase import BARRA_FIELDS, FactorBase
from GetData import DataPool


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

LABEL_HORIZON = 1  # 1 或 5，与 Config.horizon 一致；切换后重新准备数据
MIN_N_COVERAGE, WINSOR = .1, (.01, .99)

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


def process_features(x):
    """保留输入布局：baseline 标准化后填 0，并附加有效覆盖率。"""
    valid = np.isfinite(x)
    result = np.empty((x.shape[1], x.shape[0] + 1), dtype=np.float32)
    result[:, :-1] = np.nan_to_num(x.T, nan=0.)
    result[:, -1] = valid.mean(axis=0)
    return result, valid.any(axis=0)


def mask_file(name):
    return 'active.npy' if name == 'active' else f'{name}_valid.npy'


def process_signal(signal, ids, domains, universe, ret, out):
    """逐日写入密集特征；统一返回各域 Valid 与 Active 掩码。"""
    shape = (len(signal), len(ids))
    arrays = {
        name: open_memmap(
            out / f'{name}.npy', mode='w+', dtype=np.float32,
            shape=(*shape, len(cols) + 1)
        )
        for name, cols in domains.items()
    }  # (T,N,K+1)
    # 记录每个交易日、每只股票在各个因子域内是否具有有效特征 (T,N)
    masks = {name: np.empty(shape, dtype=bool) for name in domains}
    masks['active'] = np.empty(shape, dtype=bool)

    label = np.full(shape, np.nan, dtype=np.float32)
    coverage = {name: np.empty((len(signal), len(cols)), dtype=np.float32)
                for name, cols in domains.items()}

    for day, raw in enumerate(signal):
        raw = raw[:, ids]   # F,N
        raw_y = ret[day + 1, ids] if day + 1 < len(ret) else None
        x, y, eligible = baseline_features(
            raw, universe[day], MIN_N_COVERAGE, WINSOR, raw_y=raw_y
        )
        # Active 保留无标签股票；训练由有限标签筛选，预测池不按未来 Y 删股。
        masks['active'][day] = universe[day] & eligible  # N
        if y is not None:
            label[day, eligible] = y
        for name, cols in domains.items():
            active = masks['active'][day]
            coverage[name][day] = np.isfinite(x[cols][:, active]).mean(axis=1) if active.any() else 0
            arrays[name][day], masks[name][day] = process_features(x[cols])
        if (day + 1) % 200 == 0 or day + 1 == len(signal):
            print(f'signal: {day+1}/{len(signal)}', flush=True)
    for name, values in coverage.items():
        np.save(out / f'{name}_factor_coverage.npy', values)  # T,F
    masks['pv_fund'] = masks['pv'] | masks['fund']
    for x in arrays.values():
        x.flush()
    for name, mask in masks.items():
        np.save(out / mask_file(name), mask)
    return masks, label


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
    # 当日风格收益仅用截至当日收盘的数据，不使用下一日 VWAP 收益标签。
    style_returns = process_style_returns(local_dates, k)
    for name in BARRA_FIELDS:
        df[f'style_return/{name}'] = style_returns[name].to_numpy()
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
    # 新增的十个风格收益必须具备足够历史，避免静默丢列后与模型设计不符。
    style_names = [f'style_return/{name}' for name in BARRA_FIELDS]
    missing = [name for name in style_names if not keep[name]]
    if missing:
        raise ValueError(f'风格收益未通过训练期覆盖率筛选，请检查历史数据: {missing}')
    names = state.columns[keep].to_numpy(dtype=str)
    if not len(names):
        raise ValueError('没有市场状态指标通过筛选')
    return state[names].fillna(0).to_numpy(dtype=np.float32), names


def process_style_returns(local_dates, k):
    """复用截面 WLS：用 t-1 日暴露解释 t 日收盘收益，得到十个风格收益。"""
    # DataPool 根据 axis 和文件大小识别存储形状、dtype，不假定 Barra 为 float32。
    with DataPool(LOCAL_ROOT, asset='stock') as data:
        dates = pd.DatetimeIndex(data.axis.trade_dates)
        ticks = pd.Index(data.axis.ticks)

        def read(field):
            values = data.read(field, dates[-1], dates[0], copy=False)
            return pd.DataFrame(values, index=dates, columns=ticks, copy=False)

        base = FactorBase('market_style_returns')
        base.dates = dates
        base.pct = read('d_essentials/pct') * .01  # 百分数转换为小数
        base.fields = {
            'barra': {name: read(field) for name, field in BARRA_FIELDS.items()},
            'industry': read('industry/industry'),
            'market_cap': read('d_essentials/circ_mv'),
        }
        print('计算十个风格因子日收益（截面 WLS）...', flush=True)
        result = base.cal_barra_ret()  # 保持收益实现日，不 shift(-1)
    # 市场状态为 [日期,10]，不带股票轴；先对齐 monitor 日期，再由 date_idx 对齐 signal。
    return result.reindex(pd.DatetimeIndex(local_dates[:k]))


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

    stock_valid = load_stock_valid(dates, ticks[ids], LOCAL_ROOT)
    if universe is not None:
        stock_valid &= universe[:len(dates), ids]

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
    # baseline 同步筛选 XY、分位数去极值、标准化，再填 0。
    signal = load_binary(SIGNAL_FILE, (t, f, n))[:len(dates)]
    return_file = {1: VWAP1_FILE, 5: VWAP5_FILE}[LABEL_HORIZON]
    ret = load_binary(return_file, (t, n))[:len(dates)]
    masks, label = process_signal(signal, ids, domains, stock_valid, ret, OUTPUT)

    for name, cols in domains.items():
        features[name] = spec(
            name,
            names=names[cols].tolist() + ['coverage'],
            factor_coverage=f'{name}_factor_coverage.npy',
            processing=dict(
                zscore=True,
                winsor=WINSOR,
                min_N_coverage=MIN_N_COVERAGE,
                min_count=2,
                fillna=0,
                label_horizon=LABEL_HORIZON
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
        style_return_sources={name: str(LOCAL_ROOT / 'stock' / f'{field}.bin')
                              for name, field in BARRA_FIELDS.items()},
        processing=dict(
            lag=0,
            window=STATE_WINDOW,
            min_periods=STATE_MIN_PERIODS,
            clip=STATE_CLIP,
            coverage=STATE_COVERAGE,
            max_gap=STATE_MAX_GAP,
            style_returns=dict(method='FactorBase.cal_barra_ret',
                                 return_field='d_essentials/pct',
                                 exposure_lag=1, return_lag=0)
        )
    )

    # ==================== 5. VWAP 收益标签 ====================
    # 收益文件已包含持有期，仅 shift(-1)，不额外截断 horizon 天。
    file = f'label_{LABEL_HORIZON}d.npy'
    np.save(OUTPUT / file, label)
    labels[str(LABEL_HORIZON)] = dict(
        file=file,
        execution_lag=1,
        normalization='cross_section_zscore',
        winsor=WINSOR,
        source=str(return_file),
        universe='tradable_t_and_finite_y_and_any_finite_raw_x',
        invalid_return='nonfinite'
    )

    # ==================== 6. Mask 有效性掩码 ====================
    # 各特征域 Valid 与公共股票池 Active 已在 Signal 阶段保存
    mask_specs = {
        name: dict(file=mask_file(name), scope='stock')
        for name in masks
    }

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
