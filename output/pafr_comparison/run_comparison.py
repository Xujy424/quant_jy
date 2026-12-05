"""Recalculate both original PAFR implementations; identical decile evaluation."""
from pathlib import Path
import sys
import json
import hashlib
from types import MethodType
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD_ROOT = ROOT.parent / 'research2workflow'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OLD_ROOT))
from GetData import DataPool
from CalcAlpha.pafr import PAFRFactor, PAFRConfig, _datetime
from v2.UpdateAlpha.analyst_forecast.afr import AFRContext, AFRConfig, PAFRFactor as OldPAFR
from UpdateData.config import ROOT as DATA_ROOT, JY_CONFIG, ZYYX_URL
import pymssql
from sqlalchemy import create_engine


def load_sources():
    engine = create_engine(ZYYX_URL, connect_args={'tds_version': '7.0', 'charset': 'utf8', 'login_timeout': 10, 'timeout': 180})
    by_year = {}
    with engine.connect() as conn:
        for year in range(2020, 2027):
            path = HERE / f'forecasts_{year}.parquet'
            if path.exists():
                raw = pl.read_parquet(path)
            else:
                sql = f"""
                    SELECT f.id, f.report_id, f.stock_code, f.organ_id, ra.author_id,
                           f.create_date, f.entrytime, f.report_year, f.forecast_np
                    FROM rpt_forecast_stk f WITH (INDEX(idx_create_date))
                    INNER HASH JOIN rpt_report_author ra ON ra.report_id=f.report_id
                    WHERE f.report_year={year} AND f.report_quarter=4
                      AND f.create_date<'{year+1}-05-01'
                      AND f.forecast_np IS NOT NULL
                      AND (f.reliability>=5 OR f.reliability IS NULL)
                """
                raw = pl.read_database(sql, conn, infer_schema_length=None).with_columns(
                    pl.col('stock_code').cast(pl.String).str.strip_chars().str.zfill(6).alias('tick'),
                    _datetime('create_date'), _datetime('entrytime'),
                    pl.col('forecast_np').cast(pl.Float64, strict=False))
                raw.write_parquet(path)
            by_year[year] = raw
            print('Forecast year', year, 'rows', len(raw), flush=True)
    engine.dispose()
    path = HERE / 'benchmark.parquet'
    if path.exists():
        index = pl.read_parquet(path)
    else:
        conn = pymssql.connect(**JY_CONFIG, login_timeout=10, timeout=90)
        try:
            index = pl.read_database("""
                SELECT q.TradingDay day, q.ClosePrice close_price
                FROM QT_IndexQuote q JOIN SecuMain s ON q.InnerCode=s.InnerCode
                WHERE s.SecuCode='000905' AND s.SecuCategory=4
                  AND q.TradingDay<'2026-10-01' ORDER BY q.TradingDay
            """, conn, infer_schema_length=None)
        finally:
            conn.close()
        index.write_parquet(path)
    return by_year, index


def calculate(pool, by_year, index):
    axis = pool.axis
    selection = np.flatnonzero((axis.trade_dates >= np.datetime64('2021-10-01')) &
                              (axis.trade_dates <= np.datetime64('2026-09-30')))
    dates = axis.trade_dates[selection]
    sources = [ROOT / 'CalcAlpha/pafr.py', OLD_ROOT / 'v2/UpdateAlpha/analyst_forecast/afr.py',
               OLD_ROOT / 'v2/UpdateAlpha/analyst_forecast/utils.py']
    digest = hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest()
    manifest = HERE / 'manifest.json'
    cached = manifest.exists() and json.loads(manifest.read_text())['source_hash'] == digest
    if cached and (HERE / 'signals.npz').exists():
        data = np.load(HERE / 'signals.npz')
        return selection, dates, data['original'], data['current']
    old = object.__new__(AFRContext)
    old.config, old.analyst_weights, old.universe = AFRConfig(), None, 'self'
    old.data, old.conn, old._owns_conn, old._cache = pool, None, False, {}
    raw = pl.concat(list(by_year.values()), how='vertical_relaxed').filter(
        pl.col('report_year') == pl.col('create_date').dt.year()).sort([
            'tick', 'author_id', 'report_year', 'create_date', 'entrytime', 'id'])
    def reports(self, asof, start):
        # Same BETWEEN timestamp cutoff, ordering and deduplication as original SQL.
        return raw.filter((pl.col('create_date') >= pd.Timestamp(start).to_pydatetime()) &
                          (pl.col('create_date') <= pd.Timestamp(asof).to_pydatetime())).unique(
            ['report_id', 'tick', 'organ_id', 'author_id', 'report_year'],
            keep='last', maintain_order=True)
    old.reports = MethodType(reports, old)
    # Cache the original cap-weighted price LEVEL, preserving its exact formula.
    price = np.asarray(pool.load(old.config.close_field)[:axis.date_count, :], dtype=np.float32)
    cap = np.asarray(pool.load(old.config.market_value_field)[:axis.date_count, :], dtype=np.float32)
    valid = np.isfinite(price) & np.isfinite(cap) & (price > 0) & (cap > 0)
    numerator = np.sum(np.where(valid, price * cap, 0), axis=1, dtype=np.float64)
    denominator = np.sum(np.where(valid, cap, 0), axis=1, dtype=np.float64)
    market = np.divide(numerator, denominator, out=np.full(len(numerator), np.nan), where=denominator > 0)
    def market_price(self, requested):
        rows = np.searchsorted(axis.trade_dates, np.asarray(requested, dtype='datetime64[D]'), side='right')-1
        return np.where(rows >= 0, market[np.maximum(rows, 0)], np.nan)
    old.market_price = MethodType(market_price, old)
    old_factor = OldPAFR(old)
    current = PAFRFactor(PAFRConfig(), localdata=pool, connection=None, benchmark_connection=None)
    current._index_dates = index['day'].cast(pl.Date).to_numpy()
    current._index_close = index['close_price'].cast(pl.Float64).to_numpy()
    original_values = np.full((len(dates), axis.tick_count), np.nan, dtype=np.float32)
    current_values = np.full_like(original_values, np.nan)
    for i, day in enumerate(tqdm(dates, desc='Both PAFR versions', mininterval=15)):
        timestamp = pd.Timestamp(day)
        year = timestamp.year if timestamp.month >= 5 else timestamp.year-1
        current._reports = by_year[year]
        current._range = year, timestamp.date(), pd.Timestamp(year=year+1, month=4, day=30).date()
        current_values[i] = current(day)
        original_values[i] = old_factor.calculate(day)
        if i % 100 == 0:
            print('Calculated', i+1, '/', len(dates), str(day), flush=True)
    np.savez_compressed(HERE / 'signals.npz', original=original_values, current=current_values)
    manifest.write_text(json.dumps({'source_hash': digest, 'sources': list(map(str, sources)),
        'start': str(dates[0]), 'end': str(dates[-1]), 'parameters_current': vars(PAFRConfig()),
        'parameters_original': vars(AFRConfig()), 'recalculated': True}, indent=2), encoding='utf8')
    return selection, dates, original_values, current_values


def evaluate(pool, rows, dates, original, current):
    axis = pool.axis
    n = axis.tick_count
    pct = np.asarray(pool.load('d_essentials/pct')[:axis.date_count, :n], dtype=np.float64)/100
    tradable = np.asarray(pool.load('basic/tradable_t')[rows, :n]) == 1
    labels = {}
    for horizon in (1, 5, 10, 20):
        windows = np.lib.stride_tricks.sliding_window_view(pct[2:], horizon, axis=0)
        forward = np.prod(1 + windows, axis=-1)-1
        y = np.full(original.shape, np.nan)
        ok = rows < len(forward)
        y[ok] = forward[rows[ok]]
        labels[horizon] = y
    shared = tradable & np.isfinite(original) & np.isfinite(current)
    metrics, ic_metrics, group_frames = [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(17, 10), sharex=True)
    compare, comparison_ax = plt.subplots(figsize=(13, 5))
    for r, scope in enumerate(('native', 'common')):
        for c, (name, values) in enumerate((('original', original), ('current', current))):
            mask = (tradable & np.isfinite(values)) if scope == 'native' else shared
            signal = np.where(mask, values, np.nan)
            groups = np.full(signal.shape, -1, dtype=np.int8)
            coverage = mask.sum(axis=1)
            for i in range(len(dates)):
                ok = np.flatnonzero(mask[i])
                if len(ok) >= 20:
                    order = ok[np.argsort(signal[i, ok], kind='stable')]
                    groups[i, order] = np.minimum(np.arange(len(order))*10//len(order), 9)
            for h, label in labels.items():
                ics, ranks = [], []
                for i in range(len(dates)):
                    valid = mask[i] & np.isfinite(label[i])
                    if valid.sum() < 20:
                        continue
                    x, y = signal[i, valid], label[i, valid]
                    if np.std(x) == 0 or np.std(y) == 0:
                        continue
                    ics.append(np.corrcoef(x, y)[0, 1])
                    ranks.append(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
                ic_metrics.append(dict(version=name, universe=scope, horizon=h, IC=np.mean(ics),
                    RankIC=np.mean(ranks), RankICIR=np.mean(ranks)/np.std(ranks, ddof=1), valid_dates=len(ranks)))
            returns = np.full((len(dates), 10), np.nan)
            y = labels[1]
            valid = mask & np.isfinite(y)
            benchmark = np.divide(np.where(valid, y, 0).sum(axis=1), valid.sum(axis=1),
                                  out=np.full(len(dates), np.nan), where=valid.sum(axis=1)>0)
            for g in range(10):
                valid_g = valid & (groups == g)
                returns[:, g] = np.divide(np.where(valid_g, y, 0).sum(axis=1), valid_g.sum(axis=1),
                    out=np.full(len(dates), np.nan), where=valid_g.sum(axis=1)>0)
            good = np.isfinite(returns).all(axis=1) & np.isfinite(benchmark)
            ret, bench = returns[good], benchmark[good]
            d = pd.to_datetime(dates[good])
            nav = np.cumprod(1+ret, axis=0)
            bench_nav = np.cumprod(1+bench)
            relative = nav/bench_nav[:, None]-1
            ls = ret[:, -1]-ret[:, 0]
            lsnav = np.cumprod(1+ls)
            annual = len(ls)/252
            stats = dict(version=name, universe=scope, mean_stocks=float(coverage.mean()), days=len(ls),
                long_annual=nav[-1, -1]**(1/annual)-1,
                long_excess_annual=(nav[-1, -1]/bench_nav[-1])**(1/annual)-1,
                long_short_annual=lsnav[-1]**(1/annual)-1,
                long_short_sharpe=np.mean(ls)/np.std(ls, ddof=1)*np.sqrt(252),
                long_short_max_drawdown=float(np.min(lsnav/np.maximum.accumulate(np.r_[1.,lsnav])[1:]-1)))
            metrics.append(stats)
            frame = pd.DataFrame(returns, index=pd.to_datetime(dates), columns=[f'G{i+1}' for i in range(10)])
            frame['benchmark'] = benchmark
            frame.to_csv(HERE / f'{name}_{scope}_daily_returns.csv', index_label='signal_date')
            for g in range(10):
                axes[r,c].plot(d, relative[:,g], label=f'G{g+1}', linewidth=1.1)
            axes[r,c].set_title(f'{name} | {scope} coverage | mean stocks={coverage.mean():.0f}')
            axes[r,c].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            axes[r,c].grid(alpha=.25)
            axes[r,c].legend(ncol=5, fontsize=8)
            comparison_ax.plot(d, lsnav-1, label=f'{name} / {scope}')
    fig.suptitle('PAFR decile compounded excess returns | 2021-10 to 2026-09 | no costs')
    fig.tight_layout()
    fig.savefig(HERE / 'decile_returns.png', dpi=160)
    comparison_ax.set_title('G10 minus G1 compounded returns | same execution lag | no costs')
    comparison_ax.grid(alpha=.25)
    comparison_ax.legend()
    comparison_ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    compare.tight_layout()
    compare.savefig(HERE / 'long_short_comparison.png', dpi=160)
    pd.DataFrame(metrics).to_csv(HERE / 'performance.csv', index=False)
    pd.DataFrame(ic_metrics).to_csv(HERE / 'ic.csv', index=False)
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)
    print(pd.DataFrame(ic_metrics).to_string(index=False), flush=True)


if __name__ == '__main__':
    sources, benchmark = load_sources()
    with DataPool(DATA_ROOT, asset='stock') as data:
        evaluate(data, *calculate(data, sources, benchmark))
