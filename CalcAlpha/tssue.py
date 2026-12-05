"""TSSUE：用历史同比利润增量估计漂移项和波动率的标准化盈余惊喜。"""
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
    """按当日可得信息取最新报告期，披露次日起生效，与 ROE 一致。"""
    return (events.filter(pl.col("publish_date") < pd.Timestamp(asof).date())
            .sort(["tick", "period", "priority", "publish_date", "id"])
            .unique("tick", keep="last", maintain_order=True))


def quarterly_history(events, quarters):
    """逐事件生成披露时可得的单季度利润历史，按从旧到新排列。

    按股票、报告期向后匹配披露日可得的累计利润版本，避免引入后续修订。
    多取一期累计利润，用于差分得到最早一期单季利润。
    """
    if events.is_empty():
        return np.empty((0, quarters))
    # 展开历史季度，并用临时行号恢复原事件顺序。
    requests = (events.select("tick", "period", "publish_date").with_row_index("event")
                .with_columns(pl.int_ranges(pl.col("period") - quarters,
                                            pl.col("period") + 1).alias("lookup"))
                .explode("lookup").drop("period").rename({"lookup": "period"})
                .with_columns(pl.col("period").cast(events.schema["period"])))
    # 输入已按股票、报告期、披露日清洗为唯一有效版本。
    source = events.select("tick", "period", "publish_date", "profit").sort("publish_date")
    # 只匹配不晚于本事件披露日的版本，缺失季度保留为空。
    matched = (requests.sort("publish_date").join_asof(
        source, on="publish_date", by=["tick", "period"],
        strategy="backward", check_sortedness=False)
        .sort(["event", "period"]))
    cumulative = matched["profit"].to_numpy().reshape(-1, quarters + 1)
    periods = matched["period"].to_numpy().reshape(-1, quarters + 1)[:, 1:]
    # 一季度累计值即单季利润，其余季度用相邻累计值差分。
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
    """要求各期利润完整，用不含当期增量的历史均值和样本标准差标准化。"""
    # 单季利润减去年同季利润，历史样本不包含本期同比增量。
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
        reports = (pl.read_database(sql, self.connection, infer_schema_length=None)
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
