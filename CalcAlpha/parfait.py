"""PAFR：MAD稳健缩尾，联合剔除对数动量，负向残差时间衰减，
保留分析师最新观点，再按机构等权汇总。

采用发布当年的全年利润预测，默认在当日回溯183个自然日配对，
保留最近90日调整；发布和非空入库时间均须在信号日结束前可得。
动量基准采用中证500实际价格指数（000905）。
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
    mad_multiplier: float = 5.0
    negative_half_life: float = 12.0
    close_field: str = "d_essentials/close_adj"


def _datetime(column):
    text = pl.col(column).cast(pl.String)
    return pl.coalesce(
        text.str.to_datetime("%Y-%m-%d %H:%M:%S%.f", strict=False),
        text.str.to_datetime("%Y-%m-%d", strict=False),
    ).alias(column)


def _mad_clip(values, multiplier):
    """基于当日有效事件截面的标准化MAD动态缩尾。"""
    values = np.asarray(values, dtype=np.float64)
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median))
    if not np.isfinite(mad) or mad <= 0:
        return values
    return np.clip(
        values,
        median - multiplier * mad,
        median + multiplier * mad
    )


def _residual(y, x):
    """带截距联合回归，最小二乘可处理共线性，样本不足返回原值。"""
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
        """缓存年度原始数据，先按每日可得时间筛选，再配对预测报告。"""
        day = pd.Timestamp(asof).date()
        year = day.year
        if self._range != (year, params.max_history_days):
            end = day.replace(month=12, day=31)
            history_start = day.replace(month=1, day=1) - timedelta(
                days=params.max_history_days
            )
            # 读取当年全年预测并连接作者，向年初之前扩展历史窗口供配对。
            # 仅保留预测非空、可靠性至少为5或缺失的记录。
            sql = f"""
                SELECT f.id, f.report_id, f.stock_code, f.organ_id,
                       ra.author_id, f.report_year,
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
                pl.col("stock_code").cast(pl.String)
                .str.strip_chars().str.zfill(6).alias("tick"),
                _datetime("create_date"),
                _datetime("entrytime"),
                pl.col("forecast_np").cast(pl.Float64, strict=False),
            )

            # 读取中证500实际价格指数作为动量基准。
            sql = f"""
                SELECT q.TradingDay AS day, q.ClosePrice AS close_price
                FROM QT_IndexQuote q JOIN SecuMain s ON q.InnerCode=s.InnerCode
                WHERE s.SecuCode='000905' AND s.SecuCategory=4
                  AND q.TradingDay<'{end + timedelta(days=1)}'
                ORDER BY q.TradingDay
            """
            index = pl.read_database(
                sql, self.benchmark_connection, infer_schema_length=None
            )
            index_dates = index["day"].cast(pl.Date).to_numpy()
            index_close = index["close_price"].cast(pl.Float64).to_numpy()

            # 每个本地交易日匹配不晚于当日的最新指数收盘价。
            benchmark_rows = np.searchsorted(
                index_dates, self.axis.trade_dates, side="right"
            ) - 1
            self._benchmark = np.full(len(benchmark_rows), np.nan)
            valid = benchmark_rows >= 0
            self._benchmark[valid] = index_close[benchmark_rows[valid]]
            self._pair_key = None
            self._range = year, params.max_history_days

        cutoff = pd.Timestamp(day + timedelta(days=1)).to_pydatetime()
        start = day - timedelta(days=params.lookback_days)
        keys = ["tick", "author_id", "report_year"]

        # 固定年度批次内，可用集合随截止日单调扩张，
        # 行数可标识其状态，行数未变时复用配对结果。
        available = self._reports.filter(
            (pl.col("create_date") < cutoff)
            & (pl.col("entrytime") < cutoff)
            & pl.col("forecast_np").is_finite()
            & pl.col("author_id").is_not_null()
            & pl.col("organ_id").is_not_null()
        )

        pair_key = available.height
        if pair_key != self._pair_key:
            # 按股票、作者、财年排序，同报告同作者保留最新入库版本。
            reports = (
                available.sort([
                    *keys, "create_date", "entrytime", "report_id", "id"
                ])
                .unique(
                    ["report_id", "tick", "organ_id", "author_id", "report_year"],
                    keep="last",
                    maintain_order=True
                )
            )

            # 配对同一作者同财年的上一份预测，前值须有效且非零。
            # 保留原始调整率，MAD缩尾在每日有效事件截面执行。
            self._pairs = (
                reports.with_columns(
                    pl.col("forecast_np").shift(1).over(keys).alias("prior_np"),
                    pl.col("create_date").shift(1).over(keys).alias("prior_date"),
                )
                .filter(
                    pl.col("prior_np").is_finite()
                    & (pl.col("prior_np") != 0)
                )
                .with_columns(
                    (
                        (pl.col("forecast_np") - pl.col("prior_np"))
                        / pl.col("prior_np").abs()
                    ).alias("afr")
                )
            )
            self._pair_key = pair_key

        # 当前报告限制在调整窗口内，配对两端均须在当日历史窗口内。
        # 按每只股票有效调整记录统计机构数，达到门槛后保留。
        return (
            self._pairs.filter(
                (pl.col("create_date").dt.date() >= start)
                & (
                    pl.col("create_date").dt.date()
                    >= day - timedelta(days=params.max_history_days)
                )
                & (
                    pl.col("prior_date").dt.date()
                    >= day - timedelta(days=params.max_history_days)
                )
            )
            .filter(
                pl.col("afr").is_finite()
                & (
                    pl.col("organ_id").n_unique().over("tick")
                    >= params.min_institutions
                )
            )
        )

    def calculate(self, asof, params, external=None):
        out = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        events = external
        if events.is_empty():
            return out

        # 剔除本地股票轴以外的证券。
        cols = np.array([
            self.axis._tick_positions.get(t, -1) for t in events["tick"]
        ])
        keep = cols >= 0
        events, cols = events.filter(pl.Series(keep)), cols[keep]
        if events.is_empty():
            return out

        # 报告日期映射至当日或之前最近交易日，并检查日期范围。
        dates = self.axis.trade_dates
        starts = np.searchsorted(
            dates,
            events["prior_date"].to_numpy().astype("datetime64[D]"),
            side="right"
        ) - 1
        ends = np.searchsorted(
            dates,
            events["create_date"].to_numpy().astype("datetime64[D]"),
            side="right"
        ) - 1
        today = self.axis.date_position(asof)

        valid = (starts >= 0) & (ends >= starts) & (ends <= today)
        events, cols, starts, ends = (
            events.filter(pl.Series(valid)),
            cols[valid],
            starts[valid],
            ends[valid]
        )
        if events.is_empty():
            return out

        close = self.localdata.load(params.close_field)
        p0, p1, p2 = (
            np.asarray(close[r, cols], dtype=np.float64)
            for r in (starts, ends, today)
        )

        benchmark = self._benchmark
        b0, b1, b2 = benchmark[starts], benchmark[ends], benchmark[today]

        # 分别计算两次预测之间、最新预测至当日的相对指数对数收益。
        with np.errstate(divide="ignore", invalid="ignore"):
            between = np.log(p1 / p0) - np.log(b1 / b0)
            post = np.log(p2 / p1) - np.log(b2 / b1)

        # 价格须为正且两段收益有限，剩余事件少于三条时返回空值。
        valid = (
            (p0 > 0) & (p1 > 0) & (p2 > 0)
            & (b0 > 0) & (b1 > 0) & (b2 > 0)
            & np.isfinite(between) & np.isfinite(post)
        )
        events = (
            events.with_columns(
                pl.Series("between", between),
                pl.Series("post", post)
            )
            .filter(pl.Series(valid))
        )
        if events.height < 3:
            return out

        # 当日有效调整事件截面MAD缩尾，再联合回归剔除动量。
        afr = _mad_clip(events["afr"], params.mad_multiplier)
        residual = _residual(
            afr, events.select("between", "post").to_numpy()
        )

        # 按报告发布后自然日数，仅对负向残差进行指数衰减。
        age = (
            np.datetime64(pd.Timestamp(asof).date())
            - events["create_date"].to_numpy().astype("datetime64[D]")
        ).astype("timedelta64[D]").astype(float)

        residual *= np.exp2(
            -np.where(residual < 0, age, 0.0)
            / params.negative_half_life
        )

        # 保留每位作者最新残差，先机构内平均，再机构间等权平均。
        stock = (
            events.with_columns(pl.Series("residual", residual))
            .sort([
                "tick", "author_id", "create_date",
                "entrytime", "report_id", "id"
            ])
            .unique(["tick", "author_id"], keep="last", maintain_order=True)
            .group_by("tick", "organ_id").agg(pl.col("residual").mean())
            .group_by("tick").agg(pl.col("residual").mean())
        )

        positions = [self.axis._tick_positions[t] for t in stock["tick"]]
        out[positions] = stock["residual"].to_numpy()
        return out


def main(root=None, start="2010-01-01", end="2026-09-30", *, save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_jy_conn, get_zyyx_conn

    connection, benchmark_connection = get_zyyx_conn(), get_jy_conn()
    try:
        with DataPool(ROOT if root is None else root, asset="stock") as localdata:
            factor = PAFRFactor(
                PAFRConfig(),
                localdata=localdata,
                connection=connection,
                benchmark_connection=benchmark_connection
            )
            return run_history(factor, start, end, save=save)
    finally:
        connection.close()
        benchmark_connection.close()
        get_zyyx_conn.cache_clear()
        get_jy_conn.cache_clear()


if __name__ == "__main__":
    main()