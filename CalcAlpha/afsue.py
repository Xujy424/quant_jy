"""AFSUE (ALSUE in Xingye): actual quarterly profit vs analyst consensus dispersion."""
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import sys

import numpy as np
import polars as pl

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.profit import read_events, latest_events, quarterly_history, align, event_values
from CalcAlpha.base.run import run_history


@dataclass(frozen=True)
class AFSUEConfig:
    variant: int = 0
    forecast_days: int = 90

    def __post_init__(self):
        if self.variant not in (0, 1) or self.forecast_days < 1:
            raise ValueError("variant must be 0/1 and forecast_days must be positive")


def seasonal_weights(profit, periods):
    """Mean same-quarter share in the prior three complete calendar years.

    All twelve historical quarterly profits must be positive, otherwise use 1/4.
    profit contains 16 consecutive quarters ending at each target period.
    """
    weights = np.full(len(profit), 0.25)
    for quarter in range(4):
        rows = np.flatnonzero(periods % 4 == quarter)
        # The previous calendar year's Q4 is quarter+1 positions before target.
        start = 16 - (quarter + 1) - 12
        years = profit[rows, start:start + 12].reshape(-1, 3, 4)
        valid = np.isfinite(years).all(axis=(1, 2)) & (years > 0).all(axis=(1, 2))
        shares = years[valid, :, quarter] / years[valid].sum(axis=2)
        weights[rows[valid]] = shares.mean(axis=1)
    return weights


class AFSUEFactor(FactorBase):
    name = "afsue"

    def __init__(self, params, *, localdata, connection):
        super().__init__(params, localdata=localdata, connection=connection)
        self._events = read_events(localdata)
        self._forecasts = {}
        self._values = {}
        self._forecast_cutoffs = {}

    def fetch(self, asof, params):
        targets = latest_events(self._events, asof)
        for year in (targets["period"] // 4).unique():
            cutoff = targets.filter(pl.col("period") // 4 == year)["publish_date"].max()
            if year in self._forecast_cutoffs and self._forecast_cutoffs[year] >= cutoff:
                continue
            sql = f"""
                SELECT id, stock_code tick, organ_id, create_date, entrytime,
                       forecast_np * 10000.0 profit
                FROM rpt_forecast_stk
                WHERE report_year={int(year)} AND report_quarter=4
                  AND create_date<'{cutoff}' AND entrytime<'{cutoff}'
                  AND forecast_np IS NOT NULL
                  AND (reliability>=5 OR reliability IS NULL)
            """
            self._forecasts[year] = (pl.read_database(sql, self.connection, infer_schema_length=None)
                .with_columns(pl.col("tick").cast(pl.String).str.strip_chars().str.zfill(6),
                              pl.col("create_date", "entrytime").cast(pl.String).str.to_datetime(strict=False),
                              pl.col("profit").cast(pl.Float64))
                .filter(pl.col("profit").is_finite() & pl.col("organ_id").is_not_null()))
            self._forecast_cutoffs[year] = cutoff
        return targets

    def _consensus(self, targets, days):
        means, scales = np.full(len(targets), np.nan), np.full(len(targets), np.nan)
        targets = targets.with_columns((pl.col("period") // 4).alias("year"))
        for year in targets["year"].unique():
            subset = targets.filter(pl.col("year") == year)
            # Range join only current targets to their fiscal-year forecasts.
            forecasts = (subset.select("event", "tick", "publish_date")
                .join(self._forecasts[year], on="tick", how="inner")
                .filter((pl.col("create_date") < pl.col("publish_date").cast(pl.Datetime))
                        & (pl.col("entrytime") < pl.col("publish_date").cast(pl.Datetime))
                        & (pl.col("create_date") >=
                           (pl.col("publish_date") - timedelta(days=days)).cast(pl.Datetime)))
                .sort(["event", "organ_id", "create_date", "entrytime", "id"])
                .unique(["event", "organ_id"], keep="last")
                .group_by("event").agg(pl.col("profit").mean().alias("mean"),
                                      pl.col("profit").std(ddof=1).alias("std")))
            indices = forecasts["event"].to_numpy()
            means[indices] = forecasts["mean"].to_numpy()
            scales[indices] = forecasts["std"].to_numpy()
        return means, scales

    def calculate(self, asof, params, external=None):
        targets = self.fetch(asof, params) if external is None else external
        if targets.is_empty():
            return np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        values = event_values(targets, self._values.setdefault(params, {}),
                              lambda pending: self._calculate_events(pending, params))
        return align(self.axis, targets, values)

    def _calculate_events(self, targets, params):
        profit = quarterly_history(self._events, targets, 16 if params.variant else 1)
        weights = (seasonal_weights(profit, targets["period"].to_numpy())
                   if params.variant else np.full(len(targets), 0.25))
        mean, std = self._consensus(targets, params.forecast_days)
        values = np.full(len(targets), np.nan)
        valid = np.isfinite(profit[:, -1]) & np.isfinite(mean) & np.isfinite(std) & (std > 0)
        # Scale both the annual forecast mean and its dispersion to one quarter.
        values[valid] = (profit[valid, -1] / weights[valid] - mean[valid]) / std[valid]
        return values


def main(root=None, start="2010-01-01", end="2026-09-30", *, save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_zyyx_conn
    connection = get_zyyx_conn()
    try:
        with DataPool(ROOT if root is None else root, asset="stock") as localdata:
            return run_history(AFSUEFactor(AFSUEConfig(), localdata=localdata, connection=connection),
                               start, end, save=save)
    finally:
        connection.close()
        get_zyyx_conn.cache_clear()


if __name__ == "__main__":
    main()
