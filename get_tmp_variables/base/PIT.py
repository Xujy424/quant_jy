"""通用财务指标 PIT 生产框架。首次披露锁定，缺失仅允许窗口内首次有效补充。"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ReportSource:
    table: str
    field: str
    where: str = ""
    priority: int = 0
    company_field: str = "CompanyCode"
    period_field: str = "EndDate"
    publish_field: str = "InfoPublDate"
    id_field: str = "ID"


@dataclass(frozen=True)
class FundamentalConfig:
    name: str
    sources: tuple[ReportSource, ...]
    output_path: str
    asset: str = "stock"
    price_field: str = "d_essentials/close"

    def __post_init__(self):
        if not self.sources:
            raise ValueError("至少配置一个数据源")


def load_reports(connection, config, end):
    """读取截至 end 的历史事件，不限制起点。SQL 配置仅来自可信本地代码。"""
    import polars as pl
    cutoff = str(np.datetime64(end, "D"))
    if cutoff == "NaT":
        raise ValueError("无效截止日")
    frames = []
    for s in config.sources:
        sql = f"""
            SELECT f.{s.id_field} AS id, m.SecuCode AS tick,
                   f.{s.period_field} AS end_date,
                   f.{s.publish_field} AS publish_date,
                   f.{s.field} AS value
            FROM dbo.{s.table} AS f
            JOIN dbo.SecuMain AS m ON m.CompanyCode=f.{s.company_field}
            WHERE f.{s.publish_field} < DATEADD(day,1,CONVERT(date,'{cutoff}'))
              AND m.SecuCategory=1 AND m.SecuMarket IN (83,90) {s.where}
        """
        frame = pl.read_database(sql, connection, infer_schema_length=None).to_pandas()
        frame["source_priority"] = s.priority
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def clean_reports(reports):
    """标准化事件字段；负值及零合法，非有限数值转 NaN。"""
    f = reports.copy()
    f['tick'] = f['tick'].astype('string').str.strip().replace('', pd.NA).str.zfill(6)
    for c in ('end_date', 'publish_date'):
        f[c] = pd.to_datetime(f[c], errors='coerce').dt.normalize()
    f['value'] = pd.to_numeric(f['value'], errors='coerce').astype(float)
    f.loc[~np.isfinite(f['value']), 'value'] = np.nan
    f = f.dropna(subset=['tick', 'end_date', 'publish_date'])
    return f.loc[f.end_date <= f.publish_date].reset_index(drop=True)


def deduplicate_reports(reports):
    """同股票、同报告期、同公告日：非空优先，再按来源优先级及 ID 降序。"""
    keys = ['tick', 'end_date', 'publish_date']
    return (reports.assign(_valid=reports.value.notna())
            .sort_values(keys + ['_valid', 'source_priority', 'id'],
                         ascending=[True, True, True, False, False, False])
            .drop_duplicates(keys, keep='first').drop(columns='_valid')
            .reset_index(drop=True))


def disclosure_windows(reports):
    """每个报告期首次公告及任意更新报告期的最早公告（严格上界）。

    不依赖指标是否为空；跳过缺失季度也能关闭旧期窗口。
    """
    first = (reports.groupby(['tick', 'end_date'], as_index=False)['publish_date']
             .min().rename(columns={'publish_date': 'first_publish_date'})
             .sort_values(['tick', 'end_date'], ascending=[True, False]))
    running = first.groupby('tick', sort=False)['first_publish_date'].cummin()
    first['next_publish_date'] = running.groupby(first['tick'], sort=False).shift(1)
    return first.reset_index(drop=True)


def select_first_valid(reports, windows):
    """保留首次公告（含 NaN）及窗口内首次非空补充；不接受后续修订。

    首次公告若已迟于更新报告期，仍保留该原始事件供历史季度查询；
    但不允许其后续补充，且不会进入当前指标日频序列。
    """
    keys = ['tick', 'end_date']
    f = reports.merge(windows, on=keys, how='left', validate='many_to_one')
    f = f.sort_values(keys + ['publish_date']).reset_index(drop=True)
    first = f.publish_date.eq(f.first_publish_date)
    in_window = f.next_publish_date.isna() | f.publish_date.lt(f.next_publish_date)
    eligible = f.value.notna() & in_window
    count = eligible.groupby([f[k] for k in keys], sort=False).cumsum()
    supplement = eligible & count.eq(1) & ~first
    f['event_type'] = np.where(first, 'first', 'supplement')
    return f.loc[first | supplement].reset_index(drop=True)


def select_latest_period(events):
    """当前指标专用投影：同日取最新期，迟发旧期不得覆盖新期。"""
    f = (events.sort_values(['tick', 'publish_date', 'end_date'])
         .drop_duplicates(['tick', 'publish_date'], keep='last'))
    latest = f.groupby('tick', sort=False)['end_date'].cummax()
    return f.loc[f.end_date.eq(latest)].reset_index(drop=True)


def prepare_quarterly_reports(raw_reports):
    """保留各报告期的事件，供直接指标及未来跨期计算复用。"""
    clean = clean_reports(raw_reports)
    conflicts = clean.groupby(['tick','end_date','publish_date'])['value'].nunique(dropna=False)
    unique = deduplicate_reports(clean)
    windows = disclosure_windows(unique)
    events = select_first_valid(unique, windows)
    stats = dict(raw_report_rows=len(raw_reports), invalid_report_rows=len(raw_reports)-len(clean),
                 same_date_conflicts=int(conflicts.gt(1).sum()), unique_disclosure_rows=len(unique),
                 quarterly_event_rows=len(events), supplement_rows=int(events.event_type.eq('supplement').sum()),
                 removed_revision_or_late_supplement_rows=len(unique)-len(events))
    return events, stats


def filter_pit_reports(raw_reports):
    events, stats = prepare_quarterly_reports(raw_reports)
    pit = select_latest_period(events)
    stats.update(pit_report_rows=len(pit), pit_missing_values=int(pit.value.isna().sum()),
                 removed_old_period_events=len(events)-len(pit))
    return pit, stats


def align_daily(reports, dates, ticks, close=None):
    """公告日严格早于交易日；直接索引事件值，NaN 不跨期填充。"""
    dates = np.asarray(dates, dtype='datetime64[D]')
    if np.isnat(dates).any() or np.any(dates[1:] <= dates[:-1]):
        raise ValueError('交易日轴必须严格递增且无 NaT')
    shape = (len(dates), len(ticks))
    if close is not None and np.shape(close) != shape:
        raise ValueError('close 形状与日期、股票轴不一致')
    result = np.full(shape, np.nan, dtype=np.float32)
    positions = {str(tick): i for i, tick in enumerate(ticks)}
    if len(positions) != len(ticks):
        raise ValueError('股票轴重复')
    for tick, group in reports.groupby('tick', sort=False):
        col = positions.get(str(tick))
        if col is None:
            continue
        group = group.sort_values('publish_date')
        published = group.publish_date.to_numpy(dtype='datetime64[D]')
        if np.any(published[1:] <= published[:-1]):
            raise ValueError('日频输入存在重复公告日，请先 select_latest_period')
        idx = np.searchsorted(published, dates, side='left') - 1
        ok = idx >= 0
        result[ok, col] = group.value.to_numpy(dtype=float)[idx[ok]]
    if close is not None:
        result[~np.isfinite(close) | (close <= 0)] = np.nan
    return result


def resolve_dates(axis, start=None, end=None):
    dates = np.asarray(axis.trade_dates, dtype='datetime64[D]')
    if not len(dates) or np.isnat(dates).any() or np.any(dates[1:] <= dates[:-1]):
        raise ValueError('无效交易日轴')
    start = dates[0] if start is None else np.datetime64(start, 'D')
    end = dates[-1] if end is None else np.datetime64(end, 'D')
    if np.isnat(start) or np.isnat(end) or start > end:
        raise ValueError('日期范围无效')
    left = int(np.searchsorted(dates, start))
    right = int(np.searchsorted(dates, end, side='right'))
    if left >= right:
        raise ValueError('区间内没有交易日')
    return left, right, dates[left:right]


def save_matrix(root, config, axis, values, left, right):
    from UpdateData.utils import ensure_memmap
    path = Path(root) / config.asset / config.output_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if values.shape != (right-left, axis.tick_count):
        raise ValueError('写入矩阵形状错误')
    matrix = ensure_memmap(path, (len(axis.full_dates), len(axis.full_ticks)), dtype=np.float32)
    try:
        matrix[left:right] = np.nan
        matrix[left:right, :axis.tick_count] = values
    finally:
        matrix.flush()
        del matrix
    return path


def coverage_statistics(values, close):
    valid = np.isfinite(close) & (close > 0)
    n = int(valid.sum())
    m = int((valid & np.isfinite(values)).sum())
    return dict(valid_price_cells=n, valid_value_cells=m, missing_value_with_price=n-m,
                coverage=m/n if n else np.nan)


def update_fundamental(root, connection, config, start=None, end=None):
    from GetData.data_pool import DataPool
    with DataPool(root, asset=config.asset) as localdata:
        axis = localdata.axis
        left, right, dates = resolve_dates(axis, start, end)
        raw = load_reports(connection, config, dates[-1])
        pit, stats = filter_pit_reports(raw)
        close = localdata.read(config.price_field, right-1, start_date=left)
        values = align_daily(pit, dates, axis.ticks, close)
        path = save_matrix(root, config, axis, values, left, right)
        stats.update(coverage_statistics(values, close))
        stats.update(name=config.name, start=str(dates[0]), end=str(dates[-1]))
        return path, stats
