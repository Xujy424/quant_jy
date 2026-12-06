"""AFSUE（兴业称 ALSUE）：实际季度利润相对分析师一致预期的标准化偏离。"""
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


from CalcAlpha.myowns.tssue import latest_events, quarterly_history, align

@dataclass(frozen=True)
class AFSUEConfig:
    variant: int = 0
    forecast_days: int = 90

    def __post_init__(self):
        if self.variant not in (0, 1) or self.forecast_days < 1:
            raise ValueError("variant must be 0/1 and forecast_days must be positive")


def seasonal_weights(profit, periods):
    """取前三个完整自然年中，同季度利润占全年利润的比例均值。

    历史十二季利润须全部有效且为正，否则采用 1/4。
    输入为截至各事件报告期的连续十六季利润。
    """
    weights = np.full(len(profit), 0.25)
    for quarter in range(4):
        rows = np.flatnonzero(periods % 4 == quarter)
        # 上一自然年第四季度位于目标季度之前 quarter+1 个位置。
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
        # 按自然年批量取数并缓存；各事件仍以自身披露日为截止日。
        cutoff = pd.Timestamp(year + 1, 1, 1).date()
        start = pd.Timestamp(year - 6, 1, 1).date()
        # 合并普通财报、科创板财报、快报与预告，优先级为 2、2、1、0。
        # 财报限定合并、调整及完整标志；证券限定股票及市场代码 83、90。
        # 预告取归母净利润预测上下限均值；报告期回溯六年，披露早于下一年。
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
            # 统一六位证券代码、日期和利润数值类型。
            .with_columns(pl.col("tick").cast(pl.String).str.strip_chars().str.zfill(6),
                          pl.col("end_date", "publish_date").cast(pl.Datetime).dt.date(),
                          pl.col("profit").cast(pl.Float64))
            # 排除无效利润、空代码或披露日，仅保留季度末月份对应报告。
            .filter(pl.col("profit").is_finite() & pl.col("tick").is_not_null()
                    & (pl.col("publish_date") < cutoff)
                    & pl.col("publish_date").is_not_null()
                    & pl.col("end_date").dt.month().is_in([3,6,9,12]))
            # 将报告期编码为连续季度编号，便于回溯和同比匹配。
            .with_columns((pl.col("end_date").dt.year()*4
                           + pl.col("end_date").dt.month()//3-1).cast(pl.Int32).alias("period"))
            # 同日同报告期按来源优先级、记录编号保留最后一条。
            .sort(["tick", "period", "publish_date", "priority", "id"])
            .unique(["tick", "period", "publish_date"], keep="last", maintain_order=True)
            # 高优先级来源出现后，剔除随后披露的低优先级来源。
            .with_columns(pl.col("priority").cum_max().over(["tick", "period"]).alias("_priority"))
            .filter(pl.col("priority") == pl.col("_priority")).drop("_priority"))
        # 先计算全部有效披露事件，最后才筛选日频最新值。
        for year in (reports["period"] // 4).unique():
            cutoff = reports.filter(pl.col("period") // 4 == year)["publish_date"].max()
            if year in self._forecast_cutoffs and self._forecast_cutoffs[year] >= cutoff:
                continue
            # 按财年读取年度预测，预测和入库均早于该组最晚披露日。
            # 保留可靠性至少为 5 或缺失的记录，利润由万元转换为元。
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
        # 基础版采用 1/4 权重，季节权重版读取十六季利润。
        profit = quarterly_history(reports, 16 if params.variant else 1)
        weights = (seasonal_weights(profit, reports["period"].to_numpy())
                   if params.variant else np.full(len(reports), 0.25))
        mean, std = self._consensus(reports, params.forecast_days)
        # 年度预期均值与标准差同比例换算为季度，标准差须有限且为正。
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
            # 按股票连接对应财年预测，再逐事件限制预测日期和入库时间。
            forecasts = (subset.select("event", "tick", "publish_date")
                .join(self._forecasts[year], on="tick", how="inner")
                .filter((pl.col("create_date") < pl.col("publish_date").cast(pl.Datetime))
                        & (pl.col("entrytime") < pl.col("publish_date").cast(pl.Datetime))
                        & (pl.col("create_date") >=
                           (pl.col("publish_date") - timedelta(days=days)).cast(pl.Datetime)))
                # 每次披露仅保留窗口内、当时已入库的各机构最新预测。
                .sort(["event", "organ_id", "create_date", "entrytime", "id"])
                .unique(["event", "organ_id"], keep="last")
                # 机构等权求均值和样本标准差，机构不足时标准差为空。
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
