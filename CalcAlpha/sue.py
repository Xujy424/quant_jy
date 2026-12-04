"""SUE：累计利润转单季，再以历史同比变化标准化；variant=0/1。"""
from __future__ import annotations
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
def _date(value):
    return pd.Timestamp(value).date()

def _align(axis, frame, value="value"):
    result = np.full(axis.tick_count, np.nan, dtype=np.float32)
    positions = {str(tick).strip().zfill(6): i for i, tick in enumerate(axis.ticks)}
    for tick, item in frame.select("tick", value).iter_rows():
        i = positions.get(str(tick).strip().zfill(6))
        if i is not None and item is not None and np.isfinite(item):
            result[i] = item
    return result

@dataclass(frozen=True)
class SUEConfig:
    """SUE0/SUE1 的季度窗口及有效样本要求。"""

    variant: int = 0
    lookback_years: int = 4
    history_quarters: int = 8
    min_quarter_observations: int = 8
    min_change_observations: int = 4

def _quarterly_surprises(frame, config):
    """先补齐季度轴，再计算同比变化；分母仅使用此前季度。"""
    base = frame.filter(pl.col("end_date").dt.month().is_in([3, 6, 9, 12])).with_columns(
        (pl.col("end_date").dt.month() // 3).alias("quarter"),
        (pl.col("end_date").dt.year() * 4 + pl.col("end_date").dt.month() // 3 - 1).cast(pl.Int32).alias("period"))
    if base.is_empty():
        return pl.DataFrame(schema={"tick": pl.String, "sue0": pl.Float64, "sue1": pl.Float64})
    prior = base.select("tick", (pl.col("period") + 1).alias("period"),
                        pl.col("net_profit_accum").alias("prior"))
    quarterly = base.join(prior, on=["tick", "period"], how="left").with_columns(
        pl.when(pl.col("quarter") == 1).then(pl.col("net_profit_accum"))
        .otherwise(pl.col("net_profit_accum") - pl.col("prior")).alias("profit"))
    # 不能直接对不连续财报 shift(4)，否则会把缺失季度误当成连续季度。
    bounds = quarterly.group_by("tick").agg(pl.col("period").min().alias("first"), pl.col("period").max().alias("last"))
    grid = bounds.with_columns(pl.int_ranges("first", pl.col("last") + 1).alias("period")).explode("period").select("tick", "period")
    full = grid.join(quarterly, on=["tick", "period"], how="left").sort(["tick", "period"])
    full = full.with_columns((pl.col("profit") - pl.col("profit").shift(4).over("tick")).alias("change"))
    history = pl.col("change").shift(1)
    full = full.with_columns(
        history.rolling_mean(config.history_quarters, min_samples=config.min_change_observations).over("tick").alias("mean"),
        history.rolling_std(config.history_quarters, min_samples=config.min_change_observations, ddof=1).over("tick").alias("std"),
        history.pow(2).rolling_mean(config.history_quarters, min_samples=config.min_change_observations).over("tick").sqrt().alias("rms"),
        pl.col("profit").is_finite().fill_null(False).cast(pl.UInt8).rolling_sum(13, min_samples=1).over("tick").alias("count"))
    valid = (pl.col("count") >= config.min_quarter_observations) & pl.col("change").is_finite()
    return (full.with_columns(
        pl.when(valid & (pl.col("std") > 0)).then((pl.col("change") - pl.col("mean")) / pl.col("std")).otherwise(None).alias("sue0"),
        pl.when(valid & (pl.col("rms") > 0)).then(pl.col("change") / pl.col("rms")).otherwise(None).alias("sue1"))
        .filter(pl.col("end_date").is_not_null()).sort(["tick", "period"])
        .unique("tick", keep="last", maintain_order=True).select("tick", "sue0", "sue1"))


class SUEFactor(FactorBase):
    name = "sue"
    def __init__(self, params, *, localdata, connection):
        super().__init__(params, localdata=localdata, connection=connection)
        self._config = params

    @staticmethod
    def latest_report_fields(frame):
        """Keep latest metadata and each field's latest non-null value."""
        return (
            frame.sort(["tick", "end_date", "publish_date", "id"])
            .group_by(["tick", "end_date"], maintain_order=True)
            .agg(
                pl.col("id").last(),
                pl.col("publish_date").last(),
                pl.col("net_profit_accum").drop_nulls().last(),
            )
        )

    def reports(self, asof):
        """Read every report visible at *asof*, retaining report-period keys."""
        asof = _date(asof)

        start = (
            pd.Timestamp(asof) - pd.DateOffset(years=self._config.lookback_years)
        ).date()
        sql = f"""
        SELECT
            f.ID AS id, 
            s.SecuCode AS tick, 
            f.EndDate AS end_date,
            f.InfoPublDate AS publish_date,
            f.NPParentCompanyOwners AS net_profit_accum
        FROM dbo.LC_IncomeStatementAll AS f
        INNER JOIN dbo.SecuMain AS s ON f.CompanyCode = s.CompanyCode
        WHERE f.EndDate >= '{start}'
          AND f.InfoPublDate <= '{asof}'
          AND f.IfMerged = 1 AND f.IfAdjusted = 2 AND f.IfComplete = 1
          AND f.BulletinType IN (20, 30)
          AND s.SecuCategory = 1 AND s.SecuMarket IN (83, 90)
        UNION ALL
        SELECT
            f.ID AS id, 
            s.SecuCode AS tick,
            f.EndDate AS end_date,
            f.InfoPublDate AS publish_date,
            f.NPParentCompanyOwners AS net_profit_accum
        FROM dbo.LC_STIBIncomeState AS f
        INNER JOIN dbo.SecuMain AS s ON f.CompanyCode = s.CompanyCode
        WHERE f.EndDate >= '{start}'
          AND f.InfoPublDate <= '{asof}'
          AND f.IfMerged = 1 AND f.IfAdjusted = 2 AND f.IfComplete = 1
          AND s.SecuCategory = 1 AND s.SecuMarket IN (83, 90)
        """
        frame = pl.read_database(
            sql, self.connection, infer_schema_length=None
        ).with_columns(
            pl.col("tick").cast(pl.String).str.zfill(6),
            pl.col("end_date").cast(pl.Datetime, strict=False).dt.date(),
            pl.col("publish_date").cast(pl.Datetime, strict=False).dt.date(),
            pl.col("net_profit_accum").cast(pl.Float64, strict=False),
        )
        if not frame.is_empty():
            frame = (
                frame.filter(
                    pl.col("tick").is_not_null()
                    & pl.col("end_date").is_not_null()
                )
                .pipe(self.latest_report_fields)
            )
        return frame

    def fetch(self, asof, params):
        """只查询公告日不晚于 asof 的财报，修订值按可见版本选择。"""
        if params.variant not in (0, 1):
            raise ValueError("variant must be 0 or 1")
        self._config = params
        return self.reports(asof)

    def calculate(self, asof, params, external=None):
        if external.is_empty():
            return np.full(self.axis.tick_count, np.nan)
        return _align(self.axis, _quarterly_surprises(external, params), f"sue{params.variant}")


def main(root=None):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_jy_conn
    connection = get_jy_conn()
    try:
        with DataPool(ROOT if root is None else root, asset="stock") as localdata:
            factor = SUEFactor(SUEConfig(), localdata=localdata, connection=connection)
            return run_history(factor, "2010-01-01", "2026-09-30", save=True)
    finally:
        connection.close()
        get_jy_conn.cache_clear()


if __name__ == "__main__":
    main()
