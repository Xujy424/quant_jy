"""PAFR: FY2 revisions, analyst-equal aggregation and sequential momentum removal.

Use the project's May FY rollover: FY2 is last year before May, this year after.
Within 90 calendar days, regress event-level AFR on between-report excess returns,
then regress the residual on post-report excess returns (CSI 500 benchmark).
Time-weight event residuals per analyst, then equally average analysts per stock.
Report dates are available at day end; entrytime additionally gates availability.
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
    min_reports: int = 3
    revision_limit: float = 0.25
    close_field: str = "d_essentials/close_adj"
    half_life_days: float = 45.0

    def __post_init__(self):
        if not np.isfinite(self.half_life_days) or self.half_life_days <= 0:
            raise ValueError("half_life_days must be finite and positive")


def _datetime(column):
    text = pl.col(column).cast(pl.String)
    return pl.coalesce(
        text.str.to_datetime("%Y-%m-%d %H:%M:%S%.f", strict=False),
        text.str.to_datetime("%Y-%m-%d", strict=False),
    ).alias(column)

def _time_weights(report_dates, asof, half_life_days):
    """Exponential decay in calendar days; normalize within each analyst later."""
    ages = (np.datetime64(pd.Timestamp(asof).date(), "D")
            - np.asarray(report_dates, dtype="datetime64[D]")).astype(np.float64)
    return np.exp2(-ages / half_life_days)

def _residual(y, x):
    """Centered univariate OLS; constant regressors only remove the mean."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    yc, xc = y - y.mean(), x - x.mean()
    scale = np.max(np.abs(xc))
    if scale == 0:
        return yc
    xc = xc / scale
    return yc - xc * (xc @ yc / (xc @ xc))



class PAFRFactor(FactorBase):
    name = "pafr"

    def __init__(self, params, *, localdata, connection, benchmark_connection):
        super().__init__(params, localdata=localdata, connection=connection)
        self.benchmark_connection = benchmark_connection
        self._range = None

    def fetch(self, asof, params):
        """Cache one FY2 cycle; apply both PIT cutoffs before pairing."""
        day = pd.Timestamp(asof).date()
        year = day.year if day.month >= 5 else day.year - 1
        if self._range is None or not (self._range[0] == year and self._range[1] <= day <= self._range[2]):
            end = day.replace(year=year + 1, month=4, day=30)
            sql = f"""
                SELECT f.id, f.report_id, f.stock_code, ra.author_id,
                       f.create_date, f.entrytime, f.forecast_np
                FROM rpt_forecast_stk f WITH (INDEX(idx_create_date))
                INNER HASH JOIN rpt_report_author ra ON ra.report_id=f.report_id
                WHERE f.report_year={year} AND f.report_quarter=4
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
            self._index_dates = index["day"].cast(pl.Date).to_numpy()
            self._index_close = index["close_price"].cast(pl.Float64).to_numpy()
            self._range = year, day, end

        cutoff = pd.Timestamp(day + timedelta(days=1)).to_pydatetime()
        start = day - timedelta(days=params.lookback_days)
        keys = ["tick", "author_id"]
        reports = (self._reports.filter(
            (pl.col("create_date") < cutoff) & (pl.col("entrytime").is_null() | (pl.col("entrytime") < cutoff))
            & pl.col("forecast_np").is_finite()
            & pl.col("author_id").is_not_null()
        ).sort([*keys, "create_date", "entrytime", "report_id", "id"])
         .unique(["tick", "author_id", "report_id"], keep="last", maintain_order=True))
        recent = reports.filter(pl.col("create_date").dt.date() >= start)
        covered = (recent.group_by("tick").agg(pl.col("report_id").n_unique().alias("n"))
                   .filter(pl.col("n") >= params.min_reports).select("tick"))
        return (reports.with_columns(
            pl.col("forecast_np").shift(1).over(keys).alias("prior_np"),
            pl.col("create_date").shift(1).over(keys).alias("prior_date"),
        ).filter(
            (pl.col("create_date").dt.date() >= start)
            & pl.col("prior_np").is_finite() & (pl.col("prior_np") != 0)
        ).with_columns(
            ((pl.col("forecast_np") - pl.col("prior_np"))
             / pl.col("prior_np").abs())
            .clip(-params.revision_limit, params.revision_limit).alias("afr")
        ).join(covered, on="tick", how="semi"))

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
        
        benchmark_rows = np.searchsorted(self._index_dates, dates, side="right") - 1
        benchmark = np.full(len(dates), np.nan)
        ok = benchmark_rows >= 0
        benchmark[ok] = self._index_close[benchmark_rows[ok]]
        b0, b1, b2 = benchmark[starts], benchmark[ends], benchmark[today]

        with np.errstate(divide="ignore", invalid="ignore"):
            between = p1 / p0 - b1 / b0
            post = p2 / p1 - b2 / b1
        valid = ((p0 > 0) & (p1 > 0) & (p2 > 0) & (b0 > 0) & (b1 > 0) & (b2 > 0) & np.isfinite(between) & np.isfinite(post))
        events = (events.with_columns(pl.Series("between", between), pl.Series("post", post))
                 .filter(pl.Series(valid)))
        if events.height < 3:
            return out
        
        residual = _residual(events["afr"], events["between"])
        residual = _residual(residual, events["post"])
        weights = _time_weights(events["create_date"].to_numpy(), asof, params.half_life_days)
        stock = (events.with_columns(pl.Series("residual", residual), pl.Series("weight", weights))
                 .group_by("tick", "author_id").agg(
                     ((pl.col("residual") * pl.col("weight")).sum()
                      / pl.col("weight").sum()).alias("residual"))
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
