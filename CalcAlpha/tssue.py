"""TSSUE: seasonal random walk with drift estimated from eight prior changes."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history



def latest_events(events, asof):
    """Use the latest PIT period, strictly after the disclosure date like ROE."""
    return (events.filter(pl.col("publish_date") < pd.Timestamp(asof).date())
            .sort(["tick", "period", "priority", "publish_date", "id"])
            .unique("tick", keep="last", maintain_order=True))


def quarterly_history(events, quarters):
    """Each row is one event's PIT single-quarter history, oldest to newest.

    Match each cumulative value to its version available at that target's
    disclosure, using a grouped as-of join rather than a daily dense panel.
    One extra cumulative quarter is needed to difference the oldest quarter.
    """
    if events.is_empty():
        return np.empty((0, quarters))
    requests = (events.select("tick", "period", "publish_date").with_row_index("event")
                .with_columns(pl.int_ranges(pl.col("period") - quarters,
                                            pl.col("period") + 1).alias("lookup"))
                .explode("lookup").drop("period").rename({"lookup": "period"})
                .with_columns(pl.col("period").cast(events.schema["period"])))
    # Input has already been cleaned to one effective version per disclosure date.
    source = events.select("tick", "period", "publish_date", "profit").sort("publish_date")
    matched = (requests.sort("publish_date").join_asof(
        source, on="publish_date", by=["tick", "period"],
        strategy="backward", check_sortedness=False)
        .sort(["event", "period"]))
    cumulative = matched["profit"].to_numpy().reshape(-1, quarters + 1)
    periods = matched["period"].to_numpy().reshape(-1, quarters + 1)[:, 1:]
    return np.where(periods % 4 == 0, cumulative[:, 1:],
                    cumulative[:, 1:] - cumulative[:, :-1])

def align(axis, targets, values):
    out = np.full(axis.tick_count, np.nan, dtype=np.float32)
    positions = np.array([axis._tick_positions.get(t, -1) for t in targets["tick"]], dtype=np.intp)
    valid = (positions >= 0) & np.isfinite(values)
    out[positions[valid]] = values[valid]
    return out


@dataclass(frozen=True)
class TSSUEConfig:
    history_quarters: int = 8

    def __post_init__(self):
        if self.history_quarters < 2:
            raise ValueError("history_quarters must be at least 2")


def standardized_surprise(profit):
    """Require every historical quarter; sample std excludes the current change."""
    changes = profit[:, 4:] - profit[:, :-4]
    history = changes[:, :-1]
    scale = history.std(axis=1, ddof=1)
    out = np.full(len(profit), np.nan)
    valid = np.isfinite(changes).all(axis=1) & (scale > 0)
    out[valid] = (changes[valid, -1] - history[valid].mean(axis=1)) / scale[valid]
    return out


class TSSUEFactor(FactorBase):
    name = "tssue"

    def __init__(self, params, *, localdata, connection):
        super().__init__(params, localdata=localdata, connection=connection)
        self._events = {}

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
        reports = (pl.read_database(sql, self.connection, infer_schema_length=None)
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
        profit = quarterly_history(reports, params.history_quarters + 5)
        self._events[key] = reports.with_columns(
            pl.Series("value", standardized_surprise(profit)))
        return latest_events(self._events[key], asof)

    def calculate(self, asof, params, external=None):
        return align(self.axis, external, external["value"].to_numpy())



def main(root=None, start="2010-01-01", end="2026-09-30", *, save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_jy_conn
    connection = get_jy_conn()
    try:
        with DataPool(ROOT if root is None else root, asset="stock") as localdata:
            return run_history(TSSUEFactor(TSSUEConfig(), localdata=localdata, connection=connection),
                               start, end, save=save)
    finally:
        connection.close()
        get_jy_conn.cache_clear()



if __name__ == "__main__":
    main()
