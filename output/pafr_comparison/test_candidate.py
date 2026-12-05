"""Isolated seven-rule PAFR experiment. Does not modify production factor code."""
from pathlib import Path
import sys
import importlib.util
from types import MethodType
import hashlib
import json

import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('previous_comparison', BASE/'run_comparison.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
OUT = BASE/'candidate'
OUT.mkdir(exist_ok=True)


def candidate(pool):
    axis = pool.axis
    rows = np.flatnonzero((axis.trade_dates >= np.datetime64('2021-10-01')) &
                         (axis.trade_dates <= np.datetime64('2026-09-30')))
    dates = axis.trade_dates[rows]
    if (OUT/'signals.npy').exists():
        cached = np.load(OUT/'signals.npy')
        assert cached.shape == (len(dates), axis.tick_count)
        return rows, dates, cached
    raw = pl.concat([pl.read_parquet(p) for p in sorted(BASE.glob('forecasts_*.parquet'))],
                    how='vertical_relaxed').filter(
        (pl.col('report_year') == pl.col('create_date').dt.year()) &
        pl.col('entrytime').is_not_null() & pl.col('author_id').is_not_null() &
        pl.col('organ_id').is_not_null()).sort('create_date')
    times = raw['create_date'].to_numpy()
    context = object.__new__(previous.AFRContext)
    context.config, context.analyst_weights, context.universe = previous.AFRConfig(), None, 'self'
    context.data, context.conn, context._owns_conn, context._cache = pool, None, False, {}
    def reports(self, asof, start):
        # End-of-day signal: both publication and entry must precede next midnight.
        cutoff = pd.Timestamp(asof)+pd.Timedelta(days=1)
        a, b = np.searchsorted(times, [np.datetime64(start), cutoff.to_datetime64()])
        return (raw.slice(int(a), int(b-a)).filter(pl.col('entrytime') < cutoff.to_pydatetime())
                .sort(['tick','author_id','report_year','create_date','entrytime','id'])
                .unique(['report_id','tick','organ_id','author_id','report_year'],
                        keep='last', maintain_order=True))
    context.reports = MethodType(reports, context)
    index = pl.read_parquet(BASE/'benchmark.parquet')
    index_dates = index['day'].cast(pl.Date).to_numpy()
    index_close = index['close_price'].cast(pl.Float64).to_numpy()
    def market_price(self, requested):
        positions = np.searchsorted(index_dates, np.asarray(requested,dtype='datetime64[D]'), side='right')-1
        return np.where(positions >= 0, index_close[np.maximum(positions, 0)], np.nan)
    context.market_price = MethodType(market_price, context)
    factor = previous.OldPAFR(context)
    out = np.full((len(dates),axis.tick_count), np.nan,dtype=np.float32)
    for i, day in enumerate(tqdm(dates,desc='Seven-rule candidate',mininterval=15)):
        out[i] = factor.calculate(day)
        if i % 200 == 0:
            print('candidate',i+1,'/',len(dates),str(day),flush=True)
    np.save(OUT/'signals.npy',out)
    return rows,dates,out


if __name__ == '__main__':
    source = previous.ROOT/'CalcAlpha/pafr.py'
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    with previous.DataPool(previous.DATA_ROOT,asset='stock') as pool:
        rows,dates,values = candidate(pool)
        baseline = np.load(BASE/'signals.npz')
        # Same evaluation as previous run; "original" means current baseline here.
        previous.HERE = OUT
        previous.evaluate(pool,rows,dates,baseline['current'],values)
        # A three-way common-stock check, including the original research version.
        common = np.isfinite(values)&np.isfinite(baseline['current'])&np.isfinite(baseline['original'])
        triple = OUT/'three_way_common'
        triple.mkdir(exist_ok=True)
        previous.HERE = triple
        previous.evaluate(pool,rows,dates,np.where(common,baseline['original'],np.nan),
                          np.where(common,values,np.nan))
        previous.HERE = OUT
    after = hashlib.sha256(source.read_bytes()).hexdigest()
    assert before == after, 'Production PAFR was changed'
    (OUT/'methodology.json').write_text(json.dumps(dict(
        labels={'original':'current baseline', 'current':'candidate'},
        triple_labels={'original':'original research version','current':'candidate'},
        benchmark='CSI500 actual price index 000905',lookback_days=90,max_history_days=183,
        min_institutions=3,revision_limit=.25,publication_cutoff='next midnight',
        entrytime_cutoff='next midnight; null entries excluded',
        regression='joint OLS with intercept, log excess returns',
        aggregation='latest per analyst; equal within institutions; equal institutions',
        fiscal_year='report_year == publication year',production_hash=after,
        production_unchanged=True),indent=2),encoding='utf8')
