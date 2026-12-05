"""AFSUE (ALSUE in Xingye): actual quarterly profit vs analyst consensus dispersion."""
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import sys

import numpy as np
import polars as pl
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history


from CalcAlpha.tssue import latest_events, quarterly_history, align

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

    def __init__(self, params, *, localdata, connection, financial_connection):
        super().__init__(params, localdata=localdata, connection=connection)
        self.financial_connection = financial_connection
        self._events = {}
        self._forecasts = {}
        self._forecast_cutoffs = {}

    def fetch(self, asof, params):
        year = pd.Timestamp(asof).year
        key = (year, params)
        if key in self._events:
            return latest_events(self._events[key], asof)
        # Load a calendar-year batch; every calculation still uses its own PIT date.
        cutoff = pd.Timestamp(year + 1, 1, 1).date()
        start = pd.Timestamp(year - 6, 1, 1).date()
        sql = f"""
            SELECT f.ID id, s.SecuCode tick, f.EndDate end_date,
                   f.InfoPublDate publish_date, f.NPParentCompanyOwners profit, 2 priority
            FROM dbo.LC_IncomeStatementAll f
            JOIN dbo.SecuMain s ON f.CompanyCode=s.CompanyCode
            WHERE f.EndDate>='{start}' AND f.InfoPublDate<'{cutoff}'
              AND f.IfMerged=1 AND f.IfAdjusted=2 AND f.IfComplete=1
              AND f.BulletinType IN (20,30)
              AND s.SecuCategory=1 AND s.SecuMarket IN (83,90)
            UNION ALL
            SELECT f.ID, s.SecuCode, f.EndDate, f.InfoPublDate, f.NPParentCompanyOwners, 2
            FROM dbo.LC_STIBIncomeState f
            JOIN dbo.SecuMain s ON f.CompanyCode=s.CompanyCode
            WHERE f.EndDate>='{start}' AND f.InfoPublDate<'{cutoff}'
              AND f.IfMerged=1 AND f.IfAdjusted=2 AND f.IfComplete=1
              AND s.SecuCategory=1 AND s.SecuMarket IN (83,90)
            UNION ALL
            SELECT f.ID, s.SecuCode, f.EndDate, f.InfoPublDate,
                   f.NPParentCompanyOwners, 1
            FROM dbo.DZ_FSPerformedLetters f
            JOIN dbo.SecuMain s ON f.CompanyCode=s.CompanyCode
            WHERE f.EndDate>='{start}' AND f.InfoPublDate<'{cutoff}'
              AND s.SecuCategory=1 AND s.SecuMarket IN (83,90)
            UNION ALL
            SELECT f.ID, s.SecuCode, f.EndDate, f.InfoPublDate,
                   (f.EProfitFloor+f.EProfitCeiling)/2.0, 0
            FROM dbo.DZ_PerformanceForecast f
            JOIN dbo.SecuMain s ON f.CompanyCode=s.CompanyCode
            WHERE f.EndDate>='{start}' AND f.InfoPublDate<'{cutoff}'
              AND f.ForecastObject=10
              AND s.SecuCategory=1 AND s.SecuMarket IN (83,90)
        """
        reports = (pl.read_database(sql, self.financial_connection, infer_schema_length=None)
            .with_columns(pl.col("tick").cast(pl.String).str.strip_chars().str.zfill(6),
                          pl.col("end_date", "publish_date").cast(pl.Datetime).dt.date(),
                          pl.col("profit").cast(pl.Float64))
            .filter(pl.col("profit").is_finite() & pl.col("tick").is_not_null()
                    & (pl.col("publish_date") < cutoff)
                    & pl.col("publish_date").is_not_null()
                    & pl.col("end_date").dt.month().is_in([3,6,9,12]))
            .with_columns((pl.col("end_date").dt.year()*4
                           + pl.col("end_date").dt.month()//3-1).cast(pl.Int32).alias("period"))
            .sort(["tick", "period", "publish_date", "priority", "id"])
            .unique(["tick", "period", "publish_date"], keep="last", maintain_order=True)
            .with_columns(pl.col("priority").cum_max().over(["tick", "period"]).alias("_priority"))
            .filter(pl.col("priority") == pl.col("_priority")).drop("_priority"))
        # Compute every disclosure event before selecting the daily latest value.
        for year in (reports["period"] // 4).unique():
            cutoff = reports.filter(pl.col("period") // 4 == year)["publish_date"].max()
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
        profit = quarterly_history(reports, 16 if params.variant else 1)
        weights = (seasonal_weights(profit, reports["period"].to_numpy())
                   if params.variant else np.full(len(reports), 0.25))
        mean, std = self._consensus(reports, params.forecast_days)
        actual, expected, scale = profit[:, -1], weights * mean, weights * std
        values = np.full(len(reports), np.nan)
        valid = np.isfinite(actual) & np.isfinite(expected) & np.isfinite(scale) & (scale > 0)
        values[valid] = (actual[valid] - expected[valid]) / scale[valid]
        self._events[key] = reports.with_columns(pl.Series("value", values))
        return latest_events(self._events[key], asof)

    def _consensus(self, targets, days):
        means, scales = np.full(len(targets), np.nan), np.full(len(targets), np.nan)
        targets = targets.with_row_index("event").with_columns((pl.col("period") // 4).alias("year"))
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
        return align(self.axis, external, external["value"].to_numpy())



def main(root=None, start="2010-01-01", end="2026-09-30", *, save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_zyyx_conn, get_jy_conn
    connection, financial_connection = get_zyyx_conn(), get_jy_conn()
    try:
        with DataPool(ROOT if root is None else root, asset="stock") as localdata:
            return run_history(AFSUEFactor(AFSUEConfig(), localdata=localdata, connection=connection,
                                          financial_connection=financial_connection),
                               start, end, save=save)
    finally:
        connection.close()
        financial_connection.close()
        get_zyyx_conn.cache_clear()
        get_jy_conn.cache_clear()


if __name__ == "__main__":
    main()
