"""华安成长日历：月末计算，下月持有；直接运行保存到 factor_pool。"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from CalcFactor.base.core import FactorBase
from CalcFactor.base.run import run_history


def load_events(connection, start_year, end):
    """区分正式单季、正式累计、快报累计和预告累计。"""
    end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    sources = [
        ('LC_QIncomeStatementNew', 2, 0,
         'NPFromParentCompanyOwners parent, OperatingProfit operating', 'f.Mark IN (1,2)'),
        # 扣非同比主要对应原披露单季金额，不混入后来比较期重算值。
        ('LC_QFinancialIndexNew', 2, 0, 'NetProfitCut deducted', 'f.Mark=2'),
        ('LC_IncomeStatementAll', 2, 1,
         'NPParentCompanyOwners parent, OperatingProfit operating',
         'f.IfMerged=1 AND f.IfAdjusted IN (1,2) AND f.IfComplete=1 AND f.BulletinType IN (20,30)'),
        ('LC_STIBIncomeState', 2, 1,
         'NPParentCompanyOwners parent, OperatingProfit operating',
         'f.IfMerged=1 AND f.IfAdjusted IN (1,2) AND f.IfComplete=1'),
        ('LC_MainIndexNew', 2, 1, 'NetProfitCut deducted', '1=1'),
        ('LC_STIBMainIndex', 2, 1, 'NetProfitCut deducted', 'f.IfMerged=1 AND f.IfAdjusted IN (1,2)'),
        ('DZ_FSPerformedLetters', 1, 1,
         'NPParentCompanyOwners parent, NetProfitCut deducted, OperatingProfit operating', '1=1'),
        ('DZ_PerformanceForecast', 0, 1,
         '(f.EProfitFloor+f.EProfitCeiling)/2.0 parent', 'f.ForecastObject=10'),
    ]
    frames = []
    for table, priority, basis, fields, condition in sources:
        fields = ', '.join(part if part.startswith('(') else 'f.' + part
                           for part in fields.split(', '))
        sql = f"""SELECT f.ID id, s.SecuCode tick, f.EndDate end_date,
                         f.InfoPublDate publish_date, {fields}
                  FROM dbo.{table} f JOIN dbo.SecuMain s ON f.CompanyCode=s.CompanyCode
                  WHERE f.EndDate>='{start_year}-01-01' AND f.InfoPublDate<'{end}'
                    AND s.SecuCategory=1 AND s.SecuMarket IN (83,90) AND {condition}"""
        frame = pl.read_database(sql, connection, infer_schema_length=None).to_pandas()
        frame = frame.melt(['id', 'tick', 'end_date', 'publish_date'],
                           var_name='metric', value_name='value')
        frame['priority'], frame['basis'] = priority, basis
        frames.append(frame)
    listings = pl.read_database("""SELECT SecuCode tick, ListedDate listed_date FROM dbo.SecuMain
        WHERE SecuCategory=1 AND SecuMarket IN (83,90)""", connection,
        infer_schema_length=None).to_pandas()
    return pd.concat(frames, ignore_index=True), listings


def divide(numerator, denominator):
    out = np.full(np.broadcast_shapes(np.shape(numerator), np.shape(denominator)), np.nan)
    np.divide(numerator, denominator, out=out, where=np.isfinite(denominator) & (denominator != 0))
    return out


class FinancialHistory:
    """按公告日推进数组快照，不逐日重扫、分组全部财报。"""

    def __init__(self, events, ticks):
        f = events.copy()
        f['col'] = pd.Index(ticks.astype(str)).get_indexer(f.tick.astype(str).str.strip().str.zfill(6))
        f['metric'] = f.metric.map({'parent': 0, 'deducted': 1, 'operating': 2})
        end = pd.to_datetime(f.end_date)
        f['period'] = end.dt.year * 4 + end.dt.quarter - 1
        f['value'] = pd.to_numeric(f.value, errors='coerce')
        f['publish_date'] = pd.to_datetime(f.publish_date).dt.normalize()
        f = f.loc[(f.col >= 0) & np.isfinite(f.value) & end.dt.is_quarter_end]
        self.first = int(f.period.min())
        shape = (3, 2, 3, int(f.period.max()) - self.first + 1, len(ticks))
        self.values = np.full(shape, np.nan)
        f['period'] -= self.first
        f['key'] = np.ravel_multi_index(
            f[['priority', 'basis', 'metric', 'period', 'col']].to_numpy(dtype=int).T, shape)
        f = (f.sort_values(['publish_date', 'id'])
             .drop_duplicates(['publish_date', 'key'], keep='last'))
        self.dates = f.publish_date.to_numpy(dtype='datetime64[D]')
        self.keys = f.key.to_numpy()
        self.amounts = f.value.to_numpy(dtype=float)
        self.cursor = 0

    def read(self, asof):
        """公告次日起生效；返回三项单季同比、正式累计同比和利润水位。"""
        stop = np.searchsorted(self.dates, np.datetime64(asof, 'D'), side='left')
        if stop < self.cursor:
            self.values.fill(np.nan)
            self.cursor = 0
        keys = self.keys[self.cursor:stop]
        _, reverse = np.unique(keys[::-1], return_index=True)
        positions = len(keys) - 1 - reverse
        self.values.ravel()[keys[positions]] = self.amounts[self.cursor:stop][positions]
        self.cursor = stop

        cumulative = np.full(self.values.shape[2:], np.nan)
        quarterly = np.full_like(cumulative, np.nan)
        known = np.zeros_like(cumulative, dtype=bool)
        periods = np.arange(self.first, self.first + cumulative.shape[1])
        for ytd in self.values[:, 1]:
            cumulative = np.where(np.isfinite(ytd), ytd, cumulative)
        previous = np.roll(cumulative, 1, axis=1)
        previous[:, 0] = np.nan
        for direct, ytd in self.values:
            derived = np.where((periods % 4 == 0)[None, :, None], ytd, ytd - previous)
            quarterly = np.where(np.isfinite(ytd), derived, quarterly)
            quarterly = np.where(np.isfinite(direct), direct, quarterly)
            known |= np.isfinite(ytd) | np.isfinite(direct)

        latest = np.where(known, np.arange(len(periods))[None, :, None], -1).max(axis=1)
        cols = np.arange(cumulative.shape[-1])
        def take(matrix, rows):
            return np.where(rows >= 0, matrix[np.maximum(rows, 0), cols], np.nan)

        growth = np.empty((len(cols), 5))
        for metric in range(3):
            current = take(quarterly[metric], latest[metric])
            prior = take(quarterly[metric], latest[metric] - 4)
            growth[:, metric] = divide(current - prior, np.abs(prior))

        # 基数仅使用正式累计财报；TTM用累计桥接，避免四季版本混用。
        formal = self.values[2, 1, 0]
        latest = np.where(np.isfinite(formal), np.arange(len(periods))[:, None], -1).max(axis=0)
        current, prior = take(formal, latest), take(formal, latest - 4)
        growth[:, 3] = divide(current - prior, np.abs(prior))
        absolute = latest + self.first
        year = absolute // 4
        annual = np.array([take(formal, (year - offset) * 4 + 3 - self.first)
                           for offset in (1, 2, 3)])
        ttm = np.where(absolute % 4 == 3, current, current + annual[0] - prior)
        count = np.isfinite(annual).sum(axis=0)
        mean = divide(np.nansum(annual, axis=0), count)
        growth[:, 4] = divide(ttm - mean, np.abs(ttm) + np.abs(mean))
        growth[count < 2, 4] = np.nan
        return growth


@dataclass(frozen=True)
class GrowthCalendarParams:
    variant: str = 'Growth_Cal_LHN'
    tilt: float = 1.0
    lookback_years: int = 6


def zscore(values):
    valid = np.isfinite(values)
    count = valid.sum(axis=0)
    mean = divide(np.where(valid, values, 0).sum(axis=0), count)
    centered = values - mean
    scale = np.sqrt(divide(np.where(valid, centered ** 2, 0).sum(axis=0), count))
    return np.where(valid & (scale <= 1e-12), 0, divide(centered, scale))


def winsor_z(values):
    lower, upper = np.quantile(values, [.01, .99])
    return zscore(np.clip(values, lower, upper))


def neutralize(values, cap, industry, extra=None):
    """先行业内去均值，再对市值/基数回归，等价于加入全套行业哑变量。"""
    valid = np.isfinite(values) & np.isfinite(cap) & (cap > 0)
    valid &= np.isfinite(industry) & (industry > 0)
    if extra is not None:
        valid &= np.isfinite(extra)
    result = np.full(len(values), np.nan)
    if not valid.any():
        return result
    y = winsor_z(values[valid])
    x = winsor_z(np.log(cap[valid]))[:, None]
    if extra is not None:
        x = np.column_stack((x, winsor_z(extra[valid])))
    _, groups = np.unique(industry[valid], return_inverse=True)
    counts = np.bincount(groups)
    y -= (np.bincount(groups, weights=y) / counts)[groups]
    for column in range(x.shape[1]):
        x[:, column] -= (np.bincount(groups, weights=x[:, column]) / counts)[groups]
    result[valid] = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return result


def compose_states(raw, cap, industry, tilt):
    standardized = np.column_stack([
        zscore(neutralize(raw[:, i] * (1 if i < 3 else -1), cap, industry))
        for i in range(5)])
    growth = neutralize(standardized[:, :3].mean(axis=1), cap, industry)
    low = neutralize(standardized[:, 3:].mean(axis=1), cap, industry)
    neutral = neutralize(growth, cap, industry, extra=low)
    n, b = zscore(neutral), zscore(low)
    return dict(Growth=growth, LowBase=low, Growth_N=neutral,
                Growth_L=neutralize(n + tilt * b, cap, industry),
                Growth_H=neutralize(n - tilt * b, cap, industry))


def choose_calendar(returns, year, years):
    """过去years年同月多头收益增量选H/L；增量非正或样本不足时选N。"""
    h = returns.loc[(returns.index.year >= year - years) & (returns.index.year < year)]
    calendar = dict.fromkeys(range(1, 13), 'N')
    for month in calendar:
        sample = h.loc[h.index.month == month].dropna()
        if len(sample) < years:
            continue
        high, low = (sample[['H', 'L']].sub(sample.N, axis=0)).mean()
        if high > max(low, 0):
            calendar[month] = 'H'
        elif low > max(high, 0):
            calendar[month] = 'L'
    return calendar


class GrowthCalendarFactor(FactorBase):
    dependencies = ('d_essentials/total_mv', 'industry/industry', 'basic/tradable_t')

    def __init__(self, params, *, localdata, connection):
        super().__init__(params, localdata=localdata, connection=connection)
        self.name = params.variant.lower()
        self.history = None
        self.listed = None
        self._year = None
        dates = pd.DatetimeIndex(self.axis.trade_dates)
        self.month_ends = pd.DatetimeIndex(pd.Series(dates).groupby(dates.to_period('M')).last())
        # 数据轴中途截断时，不把最后一个日期误认为月末。
        last = dates[-1]
        if (last + pd.offsets.BDay()).month == last.month:
            self.month_ends = self.month_ends[:-1]
        self._states = {}
        self._calendars = {}

    def fetch(self, asof, params):
        """按信号年批量取数；当年事件仍逐公告日生效，切年时释放旧快照。"""
        position = self.month_ends.searchsorted(pd.Timestamp(asof), side='right') - 1
        if position < 0:
            return None
        day = self.month_ends[position]
        if (day, params.tilt) in self._states:
            return None
        if self._year != day.year:
            events, listings = load_events(self.connection, day.year - 5, f'{day.year}-12-31')
            self.history = FinancialHistory(events, self.axis.ticks)
            self._year = day.year
            if self.listed is None:
                listings['tick'] = listings.tick.astype(str).str.strip().str.zfill(6)
                listings['listed_date'] = pd.to_datetime(listings.listed_date)
                self.listed = listings.groupby('tick').listed_date.min().reindex(self.axis.ticks.astype(str))
        return self.history

    def states(self, day, params):
        key = (day, params.tilt)
        if key not in self._states:
            history = self.fetch(day, params)
            row = self.axis.date_position(day)
            read = lambda field: np.asarray(self.localdata.read(field, row), float)
            cap, industry = read('d_essentials/total_mv'), read('industry/industry')
            eligible = read('basic/tradable_t') == 1
            eligible &= self.listed.le(day - pd.DateOffset(years=1)).to_numpy()
            raw = history.read(day)
            raw[~eligible] = np.nan
            self._states[key] = compose_states(raw, cap, industry, params.tilt)
        return self._states[key]

    def monthly_returns(self, year, params):
        """仅计算选月前已完成年份；前10%等权毛收益，不用未来价格筛选股票。"""
        ends = self.month_ends
        selected = np.flatnonzero((ends.year >= year - params.lookback_years) & (ends.year < year))
        records, months = [], []
        for i in selected[selected > 0]:
            previous, current = ends[i - 1], ends[i]
            states = self.states(previous, params)
            rows = [self.axis.date_position(d) for d in (previous, current)]
            p0, p1 = [np.asarray(self.localdata.read('d_essentials/close_adj', row), float) for row in rows]
            returns = divide(p1 - p0, p0)
            returns[(p0 <= 0) | (p1 <= 0)] = np.nan
            ids = np.flatnonzero(np.isfinite(states['Growth_N']))
            count = max(1, int(np.ceil(len(ids) * .1)))
            record = {}
            for state in 'NHL':
                score = states[f'Growth_{state}'][ids]
                chosen = ids[np.argsort(-score, kind='stable')[:count]]
                record[state] = returns[chosen].mean() if len(chosen) else np.nan
            records.append(record)
            months.append(current)
        return pd.DataFrame(records, index=pd.DatetimeIndex(months), columns=list('NHL'))

    def calculate(self, asof, params, external=None):
        position = self.month_ends.searchsorted(pd.Timestamp(asof), side='right') - 1
        if position < 0:
            return np.full(self.axis.tick_count, np.nan)
        day = self.month_ends[position]
        states = self.states(day, params)
        if params.variant in states:
            return states[params.variant]
        holding = day.to_period('M') + 1
        if params.variant == 'Growth_Cal_Roll':
            key = (holding.year, params.lookback_years, params.tilt)
            if key not in self._calendars:
                returns = self.monthly_returns(holding.year, params)
                self._calendars[key] = choose_calendar(returns, holding.year, params.lookback_years)
            state = self._calendars[key][holding.month]
        elif params.variant == 'Growth_Cal_LHN':
            # 持有月：原LHN仅将12月从N改为H。
            state = ('H' if holding.month in (1, 6, 12) else
                     'L' if holding.month in (2, 9, 11) else 'N')
        else:
            state = ('L' if holding.month in (2, 9, 11) else
                     'N')
        return states[f'Growth_{state}']


def main(root=None, start='2013-01-01', end=None, *,
         params=GrowthCalendarParams(), save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_jy_conn
    connection = get_jy_conn()
    try:
        with DataPool(ROOT if root is None else root, asset='stock') as pool:
            factor = GrowthCalendarFactor(params, localdata=pool, connection=connection)
            return run_history(factor, start, pool.axis.trade_dates[-1] if end is None else end, save=save)
    finally:
        connection.close()
        get_jy_conn.cache_clear()


if __name__ == '__main__':
    # 在此修改日期和variant：Growth_Cal_LHN固定日历，Growth_Cal_Roll滚动日历。
    main(params=GrowthCalendarParams(variant='Growth_Cal_LHN'))
