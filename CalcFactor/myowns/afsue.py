"""AFSUE：历史季节性季度预期，RIDGE 5% 稳健标准化，40交易日衰减后联合剔除动量。"""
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


from CalcAlpha.myowns.tssue import latest_events, quarterly_history

@dataclass(frozen=True)
class AFSUEConfig:
    variant: int = 1
    forecast_days: int = 90
    min_institutions: int = 3
    ridge: float = 0.05

    def __post_init__(self):
        if (self.variant not in (0, 1) or self.forecast_days < 1
                or self.min_institutions < 3
                or not np.isfinite(self.ridge) or self.ridge < 0):
            raise ValueError("invalid AFSUE configuration")


def seasonal_weights(profit, periods):
    """取前三个完整自然年中，同季度利润占全年利润的比例均值。

    历史十二季利润须全部有效且为正，否则采用 1/4。
    输入为截至各事件报告期前一季、公告日前已知的十五季单季利润。
    """
    weights = np.full(len(profit), 0.25)
    for quarter in range(4):
        rows = np.flatnonzero(periods % 4 == quarter)
        # 向前跳过本年已经过去的 quarter 个季度。
        start = 15 - quarter - 12
        years = profit[rows, start:start + 12].reshape(-1, 3, 4)
        valid = np.isfinite(years).all(axis=(1, 2)) & (years > 0).all(axis=(1, 2))
        shares = years[valid, :, quarter] / years[valid].sum(axis=2)
        weights[rows[valid]] = shares.mean(axis=1)
    return weights


def seasonal_history(reports):
    """仅用目标公告日前已知的历史累计利润，差分得到前十五个单季利润。"""
    requests = (reports.select("tick", "period", "publish_date").with_row_index("event")
                .with_columns(pl.int_ranges(pl.col("period") - 16,
                                             pl.col("period")).alias("lookup"))
                .explode("lookup").drop("period").rename({"lookup": "period"})
                .with_columns(pl.col("period").cast(reports.schema["period"]),
                              pl.col("publish_date") - timedelta(days=1)))
    source = reports.select("tick", "period", "publish_date", "profit").sort("publish_date")
    matched = (requests.sort("publish_date").join_asof(
        source, on="publish_date", by=["tick", "period"],
        strategy="backward", check_sortedness=False).sort(["event", "period"]))
    cumulative = matched["profit"].to_numpy().reshape(-1, 16)
    periods = matched["period"].to_numpy().reshape(-1, 16)[:, 1:]
    return np.where(periods % 4 == 0, cumulative[:, 1:],
                    cumulative[:, 1:] - cumulative[:, :-1])


def _datetime(column):
    text = pl.col(column).cast(pl.String)
    return pl.coalesce(
        text.str.to_datetime("%Y-%m-%d %H:%M:%S%.f", strict=False),
        text.str.to_datetime("%Y-%m-%d", strict=False),
    ).alias(column)


class AFSUEFactor(FactorBase):
    name = "afsue"

    def __init__(self, params, *, localdata, connection, financial_connection):
        super().__init__(params, localdata=localdata, connection=connection)
        self.financial_connection = financial_connection
        self._events = {}
        self._forecasts = {}
        self._forecast_cutoffs = {}
        self._benchmark_year = None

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
        if reports.is_empty():
            self._events[key] = reports.with_columns(pl.lit(None, dtype=pl.Float64).alias("value"))
            return self._events[key]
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
                              _datetime("create_date"), _datetime("entrytime"),
                              pl.col("profit").cast(pl.Float64))
                .filter(pl.col("profit").is_finite() & pl.col("organ_id").is_not_null()))
            self._forecast_cutoffs[year] = cutoff
        # 实际单季利润取公告当日版本；季节性权重只用公告日前历史。
        actual = quarterly_history(reports, 1)[:, -1]
        weights = (seasonal_weights(seasonal_history(reports), reports["period"].to_numpy())
                   if params.variant else np.full(len(reports), 0.25))
        mean, std, anchor = self._consensus(reports, params)
        # 季度预测均值、分歧及绝对值中位数均由年度预测同比例换算。
        expected = weights * mean
        scale = np.hypot(weights * std, params.ridge * weights * anchor)
        values = np.full(len(reports), np.nan)
        valid = np.isfinite(actual) & np.isfinite(expected) & np.isfinite(scale) & (scale > 0)
        values[valid] = (actual[valid] - expected[valid]) / scale[valid]
        self._events[key] = reports.with_columns(pl.Series("value", values))
        return latest_events(self._events[key], asof)

    def _consensus(self, targets, params):
        means, scales, anchors = (np.full(len(targets), np.nan) for _ in range(3))
        targets = targets.with_row_index("event").with_columns((pl.col("period") // 4).alias("year"))
        for year in targets["year"].unique():
            subset = targets.filter(pl.col("year") == year)
            # 按股票连接对应财年预测，再逐事件限制预测日期和入库时间。
            forecasts = (subset.select("event", "tick", "publish_date")
                .join(self._forecasts[year], on="tick", how="inner")
                .filter((pl.col("create_date") < pl.col("publish_date").cast(pl.Datetime))
                        & (pl.col("entrytime") < pl.col("publish_date").cast(pl.Datetime))
                        & (pl.col("create_date") >=
                           (pl.col("publish_date") - timedelta(days=params.forecast_days)).cast(pl.Datetime)))
                # 每次披露仅保留窗口内、当时已入库的各机构最新预测。
                .sort(["event", "organ_id", "create_date", "entrytime", "id"])
                .unique(["event", "organ_id"], keep="last")
                # 机构去重后计数，至少三家；绝对值中位数用于 RIDGE 分母。
                .group_by("event").agg(pl.col("profit").mean().alias("mean"),
                                      pl.col("profit").std(ddof=1).alias("std"),
                                      pl.col("profit").abs().median().alias("anchor"),
                                      pl.len().alias("count"))
                .filter(pl.col("count") >= params.min_institutions))
            indices = forecasts["event"].to_numpy()
            means[indices] = forecasts["mean"].to_numpy()
            scales[indices] = forecasts["std"].to_numpy()
            anchors[indices] = forecasts["anchor"].to_numpy()
        return means, scales, anchors

    def calculate(self, asof, params, external=None):
        out = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        if external.is_empty():
            return out
        day = pd.Timestamp(asof)
        dates = self.axis.trade_dates
        today = self.axis.date_position(asof)
        # 中证500实际价格指数按年缓存，交易日向后匹配。
        if self._benchmark_year != day.year:
            index = pl.read_database(f"""
                SELECT q.TradingDay day, q.ClosePrice close_price
                FROM QT_IndexQuote q JOIN SecuMain s ON q.InnerCode=s.InnerCode
                WHERE s.SecuCode='000905' AND s.SecuCategory=4
                  AND q.TradingDay<'{day.year + 1}-01-01'
                ORDER BY q.TradingDay
            """, self.financial_connection, infer_schema_length=None)
            rows = np.searchsorted(index["day"].cast(pl.Date).to_numpy(), dates, side="right") - 1
            self._benchmark = np.full(len(dates), np.nan)
            valid = rows >= 0
            self._benchmark[valid] = index["close_price"].cast(pl.Float64).to_numpy()[rows[valid]]
            self._benchmark_year = day.year

        cols = np.array([self.axis._tick_positions.get(t, -1) for t in external["tick"]], dtype=np.intp)
        starts = np.searchsorted(dates, external["publish_date"].to_numpy().astype("datetime64[D]"), side="right") - 1
        values = external["value"].to_numpy().astype(float)
        valid = (cols >= 0) & (starts >= 60) & (starts <= today) & np.isfinite(values)
        cols, starts, values = (v[valid] for v in (cols, starts, values))
        if len(cols) < 10:
            return out

        close = self.localdata.load("d_essentials/close_adj")
        p0, p1, p2 = (np.asarray(close[r, cols], float) for r in (starts - 60, starts, today))
        benchmark = self._benchmark
        b0, b1, b2 = benchmark[starts - 60], benchmark[starts], benchmark[today]
        with np.errstate(divide="ignore", invalid="ignore"):
            before = np.log(p1 / p0) - np.log(b1 / b0)
            after = np.log(p2 / p1) - np.log(b2 / b1)
        # 与实验一致，仅在行情、行业和市值有效的共同截面回归。
        cap = np.asarray(self.localdata.load("d_essentials/circ_mv")[today, cols], float)
        industry = self.localdata.load("industry/industry")[today, cols]
        valid = ((p0 > 0) & (p1 > 0) & (p2 > 0) & (b0 > 0) & (b1 > 0) & (b2 > 0)
                 & np.isfinite(before) & np.isfinite(after)
                 & np.isfinite(cap) & (cap > 0) & pd.notna(industry))
        cols, starts, values, before, after = (v[valid] for v in (cols, starts, values, before, after))
        if len(cols) < 10:
            return out

        # 先按交易日年龄对称衰减，再联合剔除披露前后相对动量。
        values *= np.exp2(-(today - starts) / 40.0)
        design = np.column_stack((np.ones(len(cols)), before, after))
        out[cols] = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
        return out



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
