"""SUEF：公告日前本地一致预期与单季实际业绩之差的标准化信号。"""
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
class SUEFConfig:
    financial_lookback_years: int = 4
    history_quarters: int = 8
    min_history: int = 4
    local_np_field: str = "zyyx/con_forecast/con_np"

def _growth(expected_remainder, prior_remainder):
    ratio = expected_remainder / prior_remainder
    return np.where(prior_remainder >= 0, ratio - 1.0, 1.0 - ratio)

def _performance_forecast_value(frame):
    """Estimate forecast parent net profit from disclosed bounds or growth."""
    last = pl.col("last_profit")
    floor_from_growth = last + last.abs() * pl.col("growth_floor") / 100.0
    ceiling_from_growth = last + last.abs() * pl.col("growth_ceiling") / 100.0
    reported_floor = pl.col("profit_floor")
    reported_ceiling = pl.col("profit_ceiling")
    has_reported = reported_floor.is_finite() | reported_ceiling.is_finite()
    reported = (
        pl.when(reported_floor.is_finite() & reported_ceiling.is_finite())
        .then((reported_floor + reported_ceiling) / 2.0)
        .otherwise(pl.coalesce(reported_floor, reported_ceiling))
    )
    inferred = (
        pl.when(floor_from_growth.is_finite() & ceiling_from_growth.is_finite())
        .then((floor_from_growth + ceiling_from_growth) / 2.0)
        .otherwise(pl.coalesce(floor_from_growth, ceiling_from_growth))
    )
    return frame.with_columns(
        pl.when(has_reported).then(reported).otherwise(inferred)
        .alias("net_profit_accum")
    )

class SUEFFactor(FactorBase):
    name = "suef"
    column = "suef"
    actual_column = "net_profit_accum"
    def __init__(self, params, *, localdata, connection):
        super().__init__(params, localdata=localdata, connection=connection)
        self._config = params

    def actual_events(self, asof, history_start=None):
        asof=_date(asof)
        if history_start is None:
            try:
                history_start=asof.replace(
                    year=asof.year-self._config.financial_lookback_years
                )
            except ValueError:
                history_start=asof.replace(
                    year=asof.year-self._config.financial_lookback_years,day=28
                )
        else:
            history_start=_date(history_start)
        selects=[]
        for table in ("LC_IncomeStatementAll","LC_STIBIncomeState"):
            bulletin="AND f.BulletinType IN (20,30)" if table.endswith("All") else ""
            selects.append(
                f"""SELECT 
                    f.ID id, s.SecuCode tick,
                    f.EndDate end_date, f.InfoPublDate publish_date,
                    f.NPParentCompanyOwners net_profit_accum,
                    1 event_priority
                    FROM dbo.{table} f 
                    JOIN dbo.SecuMain s
                        ON f.CompanyCode=s.CompanyCode 
                    WHERE f.EndDate>='{history_start}'
                        AND f.InfoPublDate>='{history_start}'
                        AND f.InfoPublDate<='{asof}' 
                        AND f.IfMerged=1 
                        AND f.IfAdjusted=2
                        AND f.IfComplete=1 {bulletin} 
                        AND s.SecuCategory=1 
                        AND s.SecuMarket IN (83,90)"""
            )
        x=pl.read_database(
            " UNION ALL ".join(selects),self.connection,infer_schema_length=None
        ).with_columns(
            pl.col("tick").cast(pl.String).str.zfill(6),
            pl.col("end_date").cast(pl.Datetime,strict=False).dt.date(),
            pl.col("publish_date").cast(pl.Datetime,strict=False).dt.date(),
            pl.col("net_profit_accum").cast(pl.Float64,strict=False),
        )
        forecast = self.performance_forecast_events(asof, history_start)
        if not forecast.is_empty():
            x = pl.concat([x, forecast], how="vertical_relaxed")
        if x.is_empty(): return x
        x=(
            x.filter(pl.col("end_date").dt.month().is_in([3,6,9,12]))
           .pipe(self.latest_report_fields)
           .with_columns(
               pl.col("end_date").dt.year().alias("year"),
               (pl.col("end_date").dt.month()//3).alias("quarter"),
            )
        )
        return x

    def performance_forecast_events(self, asof, history_start):
        """Point-in-time quantitative guidance for cumulative parent profit."""
        sql=f"""SELECT
            f.ID id, s.SecuCode tick,
            f.EndDate end_date, f.InfoPublDate publish_date,
            f.EProfitFloor profit_floor,
            f.EProfitCeiling profit_ceiling,
            f.EGrowRateFloorC growth_floor,
            f.EGrowthRateCeilC growth_ceiling,
            f.LastProfit last_profit
            FROM dbo.DZ_PerformanceForecast f
            JOIN dbo.SecuMain s ON f.CompanyCode=s.CompanyCode
            WHERE f.EndDate>='{history_start}'
                AND f.InfoPublDate>='{history_start}'
                AND f.InfoPublDate<='{asof}'
                AND f.ForecastObject=10
                AND s.SecuCategory=1
                AND s.SecuMarket IN (83,90)"""
        frame=pl.read_database(sql,self.connection,infer_schema_length=None)
        if frame.is_empty():
            return pl.DataFrame(schema={
                "id": pl.Int64, "tick": pl.String,
                "end_date": pl.Date, "publish_date": pl.Date,
                "net_profit_accum": pl.Float64,
                "event_priority": pl.Int32,
            })
        numeric = (
            "profit_floor", "profit_ceiling", "growth_floor",
            "growth_ceiling", "last_profit",
        )
        return (
            frame.with_columns(
                pl.col("tick").cast(pl.String).str.zfill(6),
                pl.col("end_date").cast(pl.Datetime,strict=False).dt.date(),
                pl.col("publish_date").cast(pl.Datetime,strict=False).dt.date(),
                *(pl.col(name).cast(pl.Float64,strict=False) for name in numeric),
            )
            .pipe(_performance_forecast_value)
            .with_columns(pl.lit(0, dtype=pl.Int32).alias("event_priority"))
            .select(
                "id", "tick", "end_date", "publish_date",
                "net_profit_accum", "event_priority",
            )
            .filter(pl.col("net_profit_accum").is_finite())
        )

    @staticmethod
    def latest_report_fields(frame):
        """Latest finite field and its own disclosure date, within PIT inputs."""
        valid = pl.col("net_profit_accum").is_finite().fill_null(False)
        return (
            frame.sort([
                "tick", "end_date", "publish_date", "event_priority", "id"
            ])
            .group_by(["tick", "end_date"], maintain_order=True)
            .agg(pl.col("id").last(), pl.col("publish_date").last(),
                 pl.col("event_priority").last(),
                 pl.col("net_profit_accum").filter(valid).last(),
                 pl.col("publish_date").filter(valid).last().alias("net_profit_accum_date"))
        )

    def local_consensus(self, events, field):
        axis=self.localdata.axis
        dt=events["cutoff"].to_numpy().astype("datetime64[D]")
        rows=np.searchsorted(axis.trade_dates,dt,side="left")-1
        cols=np.array([axis._tick_positions.get(x,-1) for x in events["tick"]])
        cutoff_year=events["cutoff"].dt.year().to_numpy()
        base=np.where(events["cutoff"].dt.month().to_numpy()<5,cutoff_year-2,cutoff_year-1)
        levels=events["year"].to_numpy()-base
        out=np.full(len(events),np.nan)
        ok=(rows>=0)&(rows<axis.date_count)&(cols>=0)&(levels>=0)&(levels<4)
        matrix=self.localdata.load(field)
        out[ok]=matrix[rows[ok],levels[ok],cols[ok]]
        return out

    @staticmethod
    def _quarter_fields(events, value):
        """一次建立季度索引，直接定位四组历史值，替代四次整表连接。"""
        base = events.select("tick", "year", "quarter", value).with_row_index("_row")
        lookup = base.select("tick", "year", "quarter", pl.col(value).alias("_value"))
        fields = (base
            .join(lookup.with_columns((pl.col("quarter") + 1).alias("quarter"))
                  .rename({"_value": "prior"}), on=["tick", "year", "quarter"], how="left")
            .join(lookup.filter(pl.col("quarter") == 4)
                  .with_columns((pl.col("year") + 1).alias("year"))
                  .select("tick", "year", pl.col("_value").alias("prior_fy")), on=["tick", "year"], how="left")
            .join(lookup.with_columns((pl.col("year") + 1).alias("year"))
                  .rename({"_value": "prior_year"}), on=["tick", "year", "quarter"], how="left")
            .join(lookup.with_columns((pl.col("year") + 1).alias("year"),
                                      (pl.col("quarter") + 1).alias("quarter"))
                  .rename({"_value": "prior_before"}), on=["tick", "year", "quarter"], how="left")
            .with_columns(pl.when(pl.col("quarter") == 1).then(0.).otherwise(pl.col("prior")).alias("prior"),
                          pl.when(pl.col("quarter") == 1).then(0.).otherwise(pl.col("prior_before")).alias("prior_before"))
            .with_columns((pl.col(value) - pl.col("prior")).alias("actual_q"),
                          (pl.col("prior_year") - pl.col("prior_before")).alias("prior_q"))
            .sort("_row"))
        return tuple(fields[key].to_numpy() for key in
                     ("prior", "actual_q", "prior_fy", "prior_before", "prior_q"))

    def calculate(self, asof, params, external=None):
        events = external
        if events.is_empty():
            return np.full(self.axis.tick_count, np.nan)
        # A later report may update profit but omit revenue (or vice versa).
        # Match each actual to forecasts preceding its own disclosure.
        events = events.with_columns(
            pl.col(f"{self.actual_column}_date").alias("publish_date"),
            pl.col(f"{self.actual_column}_date").alias("cutoff"),
        ).filter(pl.col("cutoff").is_not_null())
        prior, actual_q, prior_fy, prior_before, prior_q = self._quarter_fields(
            events, self.actual_column
        )
        forecast = self.local_consensus(events, params.local_np_field)
        error = actual_q - prior_q * (
            1.0 + _growth(forecast - prior, prior_fy - prior_before)
        )
        error_col = f"_{self.column}_error"
        frame = (
            events.with_columns(pl.Series(error_col, error))
            .sort(["tick", "end_date", "publish_date"])
            .with_columns(
                (
                    pl.col(error_col)
                    / pl.col(error_col).shift(1).rolling_std(
                        window_size=params.history_quarters,
                        min_samples=params.min_history,
                        ddof=1,
                    ).over("tick")
                ).alias(self.column)
            )
            .sort(["tick", "publish_date", "end_date"])
            .unique("tick", keep="last", maintain_order=True)
            .select("tick", self.column)
        )

        return _align(self.axis, frame, self.column)

    def fetch(self, asof, params):
        """从聚源取得已披露财报、业绩预告，本地一致预期在计算时读取。"""
        self._config = params
        return self.actual_events(asof)


def main(root=None):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_jy_conn
    connection = get_jy_conn()
    try:
        with DataPool(ROOT if root is None else root, asset="stock") as localdata:
            factor = SUEFFactor(SUEFConfig(), localdata=localdata, connection=connection)
            return run_history(factor, "2010-01-01", "2026-09-30", save=True)
    finally:
        connection.close()
        get_jy_conn.cache_clear()


if __name__ == "__main__":
    main()
