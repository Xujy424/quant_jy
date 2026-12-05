"""PAFR: joint log-momentum removal, latest analyst view, equal institutions.

Use annual forecasts for each report's publication year. Pair reports within
183 calendar days and retain revisions from the latest 90 days. Publication
and non-null entrytime must both be available by the signal day's end.
Momentum benchmark: actual CSI 500 price index (000905).
"""
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history



@dataclass(frozen=True)
class PAFRConfig:
    lookback_days: int = 90
    max_history_days: int = 183
    min_institutions: int = 3
    revision_limit: float = 0.25
    close_field: str = "d_essentials/close_adj"



def _datetime(column):
    text = pl.col(column).cast(pl.String)
    return pl.coalesce(
        text.str.to_datetime("%Y-%m-%d %H:%M:%S%.f", strict=False),
        text.str.to_datetime("%Y-%m-%d", strict=False),
    ).alias(column)

def _residual(y, x):
    """Joint OLS with an intercept; lstsq also handles collinear regressors."""
    y, x = np.asarray(y, dtype=np.float64), np.asarray(x, dtype=np.float64)
    if len(y) <= x.shape[1] + 1:
        return y.copy()
    design = np.column_stack((np.ones(len(y)), x))
    return y - design @ np.linalg.lstsq(design, y, rcond=None)[0]



class PAFRFactor(FactorBase):
    name = "pafr"

    def __init__(self, params, *, localdata, connection, benchmark_connection):
        super().__init__(params, localdata=localdata, connection=connection)
        self.benchmark_connection = benchmark_connection
        self._range = None

    def fetch(self, asof, params):
        """Cache annual query ranges; enforce daily PIT cutoffs before pairing."""
        day = pd.Timestamp(asof).date()
        year = day.year
        if self._range != (year, params.max_history_days):
            end = day.replace(month=12, day=31)
            history_start = day.replace(month=1, day=1) - timedelta(days=params.max_history_days)
            sql = f"""
                SELECT f.id, f.report_id, f.stock_code, f.organ_id, ra.author_id, f.report_year,
                       f.create_date, f.entrytime, f.forecast_np
                FROM rpt_forecast_stk f WITH (INDEX(idx_create_date))
                INNER HASH JOIN rpt_report_author ra ON ra.report_id=f.report_id
                WHERE f.report_year=YEAR(f.create_date) AND f.report_quarter=4
                  AND f.create_date>='{history_start}'
                  AND f.create_date<'{end + timedelta(days=1)}'
                  AND f.forecast_np IS NOT NULL
                  AND (f.reliability>=5 OR f.reliability IS NULL)
            """
            self._reports = pl.read_database(
                sql, self.connection, infer_schema_length=None
            ).with_columns(
                pl.col("stock_code").cast(pl.String).str.strip_chars().str.zfill(6).alias("tick"),
                _datetime("create_date"), _datetime("entrytime"),
                pl.col("forecast_np").cast(pl.Float64, strict=False),
            )
            # Actual CSI 500 index levels, not an average of stock prices.
            sql = f"""
                SELECT q.TradingDay AS day, q.ClosePrice AS close_price
                FROM QT_IndexQuote q JOIN SecuMain s ON q.InnerCode=s.InnerCode
                WHERE s.SecuCode='000905' AND s.SecuCategory=4
                  AND q.TradingDay<'{end + timedelta(days=1)}'
                ORDER BY q.TradingDay
            """
            index = pl.read_database(sql, self.benchmark_connection, infer_schema_length=None)
            index_dates = index["day"].cast(pl.Date).to_numpy()
            index_close = index["close_price"].cast(pl.Float64).to_numpy()
            benchmark_rows = np.searchsorted(index_dates, self.axis.trade_dates, side="right") - 1
            self._benchmark = np.full(len(benchmark_rows), np.nan)
            valid = benchmark_rows >= 0
            self._benchmark[valid] = index_close[benchmark_rows[valid]]
            self._pair_key = None
            self._range = year, params.max_history_days

        cutoff = pd.Timestamp(day + timedelta(days=1)).to_pydatetime()
        start = day - timedelta(days=params.lookback_days)
        keys = ["tick", "author_id", "report_year"]
        # Available sets are nested by cutoff, so their row count identifies a
        # disclosure state within this annual batch (also for backward queries).
        available = self._reports.filter(
            (pl.col("create_date") < cutoff) & (pl.col("entrytime") < cutoff)
            & pl.col("forecast_np").is_finite()
            & pl.col("author_id").is_not_null() & pl.col("organ_id").is_not_null()
        )
        pair_key = (available.height, params.revision_limit)
        if pair_key != self._pair_key:
            reports = (available.sort([*keys, "create_date", "entrytime", "report_id", "id"])
                .unique(["report_id", "tick", "organ_id", "author_id", "report_year"],
                        keep="last", maintain_order=True))
            self._pairs = (reports.with_columns(
                pl.col("forecast_np").shift(1).over(keys).alias("prior_np"),
                pl.col("create_date").shift(1).over(keys).alias("prior_date"),
            ).filter(pl.col("prior_np").is_finite() & (pl.col("prior_np") != 0))
             .with_columns(
                ((pl.col("forecast_np") - pl.col("prior_np")) / pl.col("prior_np").abs())
                .clip(-params.revision_limit, params.revision_limit).alias("afr")))
            self._pair_key = pair_key
        return (self._pairs.filter(
            (pl.col("create_date").dt.date() >= start)
            & (pl.col("create_date").dt.date() >= day - timedelta(days=params.max_history_days))
            & (pl.col("prior_date").dt.date() >= day - timedelta(days=params.max_history_days))
        ).filter(pl.col("afr").is_finite()
                 & (pl.col("organ_id").n_unique().over("tick") >= params.min_institutions)))

    def calculate(self, asof, params, external=None):
        out = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        events = external
        if events.is_empty():
            return out
        
        cols = np.array([self.axis._tick_positions.get(t, -1) for t in events["tick"]])
        keep = cols >= 0
        events, cols = events.filter(pl.Series(keep)), cols[keep]
        if events.is_empty():
            return out
        
        dates = self.axis.trade_dates
        starts = np.searchsorted(dates, events["prior_date"].to_numpy().astype("datetime64[D]"), side="right") - 1
        ends = np.searchsorted(dates, events["create_date"].to_numpy().astype("datetime64[D]"), side="right") - 1
        today = self.axis.date_position(asof)
        valid = (starts >= 0) & (ends >= starts) & (ends <= today)
        events, cols, starts, ends = (events.filter(pl.Series(valid)), cols[valid], starts[valid], ends[valid])
        if events.is_empty():
            return out
        
        close = self.localdata.load(params.close_field)
        p0, p1, p2 = (np.asarray(close[r, cols], dtype=np.float64) for r in (starts, ends, today))
        
        benchmark = self._benchmark
        b0, b1, b2 = benchmark[starts], benchmark[ends], benchmark[today]

        with np.errstate(divide="ignore", invalid="ignore"):
            between = np.log(p1 / p0) - np.log(b1 / b0)
            post = np.log(p2 / p1) - np.log(b2 / b1)
        valid = ((p0 > 0) & (p1 > 0) & (p2 > 0) & (b0 > 0) & (b1 > 0) & (b2 > 0) & np.isfinite(between) & np.isfinite(post))
        events = (events.with_columns(pl.Series("between", between), pl.Series("post", post))
                 .filter(pl.Series(valid)))
        if events.height < 3:
            return out
        
        residual = _residual(events["afr"], events.select("between", "post").to_numpy())
        stock = (events.with_columns(pl.Series("residual", residual))
                 .sort(["tick", "author_id", "create_date", "entrytime", "report_id", "id"])
                 .unique(["tick", "author_id"], keep="last", maintain_order=True)
                 .group_by("tick", "organ_id").agg(pl.col("residual").mean())
                 .group_by("tick").agg(pl.col("residual").mean()))
        positions = [self.axis._tick_positions[t] for t in stock["tick"]]
        out[positions] = stock["residual"].to_numpy()
        return out


def main(root=None, start="2010-01-01", end="2026-09-30", *, save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_jy_conn, get_zyyx_conn
    connection, benchmark_connection = get_zyyx_conn(), get_jy_conn()
    try:
        with DataPool(ROOT if root is None else root, asset="stock") as localdata:
            factor = PAFRFactor(PAFRConfig(), localdata=localdata,
                                connection=connection,
                                benchmark_connection=benchmark_connection)
            return run_history(factor, start, end, save=save)
    finally:
        connection.close()
        benchmark_connection.close()
        get_zyyx_conn.cache_clear()
        get_jy_conn.cache_clear()


if __name__ == "__main__":
    main()
