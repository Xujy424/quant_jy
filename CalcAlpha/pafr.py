"""PAFR：预期修正剔除两段超额动量，分析师及机构两层等权聚合。"""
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


def _datetime(column):
    """兼容数据库的日期字符串、时间戳和空列，避免隐式转换丢失日期。"""
    text = pl.col(column).cast(pl.String)
    return pl.coalesce(
        text.str.to_datetime("%Y-%m-%d %H:%M:%S%.f", strict=False),
        text.str.to_datetime("%Y-%m-%d", strict=False),
    ).alias(column)

def _align(axis, frame, value="value"):
    result = np.full(axis.tick_count, np.nan, dtype=np.float32)
    positions = {str(tick).strip().zfill(6): i for i, tick in enumerate(axis.ticks)}
    for tick, item in frame.select("tick", value).iter_rows():
        i = positions.get(str(tick).strip().zfill(6))
        if i is not None and item is not None and np.isfinite(item):
            result[i] = item
    return result

def aggregate(frame, value, alias="value"):
    """每名分析师取最新有效值，先机构内均值，再机构间均值。"""
    order = ["tick", "author_id", "create_date", "entrytime", "report_id", "id"]
    order = [key for key in order if key in frame.columns]
    return (frame.filter(pl.col(value).is_finite())
            .sort(order).unique(["tick", "author_id"], keep="last", maintain_order=True)
            .group_by("tick", "organ_id").agg(pl.col(value).mean())
            .group_by("tick").agg(pl.col(value).mean().alias(alias)))


@dataclass(frozen=True)
class PAFRConfig:
    lookback_days: int = 90
    max_history_days: int = 183
    min_institutions: int = 3
    revision_limit: float = 0.25
    close_field: str = "d_essentials/close_adj"
    market_value_field: str = "d_essentials/circ_mv"


def _residual(y, x):
    """Return OLS residuals for one or more regressors without inversion."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) != len(y):
        raise ValueError("x must have shape (n_samples, n_regressors)")

    out = np.full(y.shape, np.nan)
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    if ok.sum() <= x.shape[1] + 1:
        out[ok] = y[ok]
        return out
    design = np.column_stack((np.ones(ok.sum()), x[ok]))
    coefficients = np.linalg.lstsq(design, y[ok], rcond=None)[0]
    out[ok] = y[ok] - design @ coefficients
    return out

class PAFRFactor(FactorBase):
    name = "pafr"
    def __init__(self, params, *, localdata, connection):
        super().__init__(params, localdata=localdata, connection=connection)
        self._config = params
        self._report_range = None
        self._reports = None
        self._market_cache = {}
        self._market_fields = None

    def reports(self, asof, start):
        """批量读取后在每日截取时点窗口，先过滤日期再去重，避免未来报告混入。"""
        asof = _date(asof)
        start = _date(start)
        if self._report_range is not None and self._report_range[0] <= start <= asof <= self._report_range[1]:
            return self._select_reports(start, asof)
        query_end = asof + pd.Timedelta(days=90)
        # 作者表的 report_id 无索引；哈希关联避免低效的重复扫描。
        sql = f"""
        SELECT
            f.id, f.report_id, f.stock_code, f.organ_id, ra.author_id,
            f.create_date, f.entrytime, f.report_year, f.forecast_np
        FROM rpt_forecast_stk f WITH (INDEX(idx_create_date))
        INNER HASH JOIN rpt_report_author ra ON ra.report_id = f.report_id
        WHERE f.create_date BETWEEN '{start}' AND '{query_end}'
            AND f.report_quarter = 4
            AND f.report_year = YEAR(f.create_date)
            AND f.forecast_np IS NOT NULL
            AND (f.reliability >= 5 OR f.reliability IS NULL)
        """
        frame = (
            pl.read_database(sql, self.connection, infer_schema_length=None)
            .with_columns(
                pl.col("stock_code").cast(pl.String).str.zfill(6).alias("tick"),
                # 朝阳永续日期可能以 varchar 返回；直接 cast 会静默变成 null。
                _datetime("create_date"),
                _datetime("entrytime"),
                pl.col("forecast_np").cast(pl.Float64, strict=False).alias("forecast_np"),
            )
        )
        self._reports = frame
        self._report_range = (start, query_end)
        return self._select_reports(start, asof)

    def _select_reports(self, start, asof):
        return (self._reports.filter(pl.col("create_date").is_between(
                    pd.Timestamp(start).to_pydatetime(), pd.Timestamp(asof).to_pydatetime()))
                .sort(["tick", "author_id", "report_year", "create_date", "entrytime", "id"])
                .unique(["report_id", "tick", "organ_id", "author_id", "report_year"],
                        keep="last", maintain_order=True))

    def filter_universe(self, frame, asof):
        """Keep event rows whose stocks are in the factor universe."""
        if frame.is_empty():
            return frame
        axis = self.localdata.axis
        positions = np.asarray([
            axis._tick_positions.get(str(tick).strip().zfill(6), -1)
            for tick in frame["tick"]
        ])
        keep = positions >= 0
        universe = np.asarray(self.localdata.read("basic/tradable", asof))[:axis.tick_count] == 1
        keep[keep] &= universe[positions[keep]]
        return frame.filter(pl.Series(keep))

    def field_values(self, field, dates, ticks):
        """Read paired date/tick values at the latest available trade date."""
        axes = self.localdata.axis
        rows = np.searchsorted(
            axes.trade_dates,
            np.asarray(dates, dtype="datetime64[D]"),
            side="right",
        ) - 1
        normalized_ticks = [str(tick).strip().zfill(6) for tick in ticks]
        cols = np.asarray(
            [axes._tick_positions.get(tick, -1) for tick in normalized_ticks],
            dtype=np.int64,
        )
        values = np.full(len(rows), np.nan)
        valid = (
            (rows >= 0)
            & (rows < axes.date_count)
            & (cols >= 0)
        )
        matrix = self.localdata.load(field)
        values[valid] = matrix[rows[valid], cols[valid]]
        return values

    def price(self, dates, ticks):
        return self.field_values(self._config.close_field, dates, ticks)

    def market_price(self, dates):
        fields = (self._config.close_field, self._config.market_value_field)
        if fields != self._market_fields:
            self._market_cache.clear()
            self._market_fields = fields
        requested = np.asarray(dates, dtype="datetime64[D]")
        missing = [day for day in np.unique(requested) if day not in self._market_cache]
        if missing:
            self._market_cache.update(zip(missing, self._market_prices(missing)))
        return np.array([self._market_cache[day] for day in requested])

    def _market_prices(self, dates):
        """Return the all-stock market-cap-weighted price for each date."""
        axes = self.localdata.axis
        requested = np.asarray(dates, dtype="datetime64[D]")
        rows = np.searchsorted(
            axes.trade_dates, requested, side="right",
        ) - 1
        result = np.full(len(rows), np.nan)
        close = self.localdata.load(self._config.close_field)
        market_value = self.localdata.load(self._config.market_value_field)

        valid_rows = (rows >= 0) & (rows < axes.date_count)
        unique_rows, inverse = np.unique(
            rows[valid_rows], return_inverse=True
        )
        prices = close[unique_rows]
        weights = market_value[unique_rows]
        valid = (
            np.isfinite(prices)
            & np.isfinite(weights)
            & (prices > 0)
            & (weights > 0)
        )
        numerator = np.sum(
            np.where(valid, prices * weights, 0.0), axis=1, dtype=np.float64
        )
        denominator = np.sum(
            np.where(valid, weights, 0.0), axis=1, dtype=np.float64
        )
        weighted_price = np.divide(
            numerator,
            denominator,
            out=np.full(len(unique_rows), np.nan),
            where=denominator > 0,
        )
        result[valid_rows] = weighted_price[inverse]
        return result

    def event_values(self, asof):
        cfg = self._config
        start_date = asof - pd.Timedelta(days=cfg.max_history_days)
        keys = ["tick", "author_id", "report_year"]
        events = self.reports(asof, start_date).with_columns(
            pl.col("forecast_np").shift().over(keys).alias("prior_np"),
            pl.col("create_date").shift().over(keys).alias("prior_date"),
        ).with_columns(
            (pl.col("create_date") - pl.col("prior_date")).dt.total_days().alias("gap_days"),
            ((pl.col("forecast_np") - pl.col("prior_np")) / pl.col("prior_np").abs()).clip(-cfg.revision_limit, cfg.revision_limit).alias("afr_event"),
        )
        events = events.filter(
            pl.col("prior_date").is_not_null()  # Exclude first forecasts.
            & (pl.col("create_date") >= _date(asof) - pd.Timedelta(days=cfg.lookback_days))  # Apply the recent lookback.
            & pl.col("afr_event").is_finite()
            & (pl.col("organ_id").n_unique().over("tick") >= cfg.min_institutions)  # Require enough institutions.
        )
        return self.filter_universe(events, asof)

    def fetch(self, asof, params):
        """查询截至计算日的报告，保持原来的报告过滤与事件窗口。"""
        self._config = params
        return self.event_values(_date(asof))

    def excess_momentum(self, starts, ends, ticks):
        stock_momentum = np.log(
            self.price(ends, ticks)
            / self.price(starts, ticks)
        )
        market_momentum = np.log(
            self.market_price(ends)
            / self.market_price(starts)
        )
        return stock_momentum - market_momentum

    def calculate(self, asof, params, external=None):
        asof = _date(asof)
        events = external
        if events.is_empty():
            return np.full(self.axis.tick_count, np.nan)
        
        ticks = events["tick"].to_list()
        between = self.excess_momentum(
            events["prior_date"], events["create_date"], ticks
        )
        post = self.excess_momentum(
            events["create_date"], [asof] * len(events), ticks
        )
        events = events.with_columns(
            pl.Series("between", between),
            pl.Series("post", post),
        )
        momentum = events.select("between", "post").to_numpy()
        events = events.with_columns(
            pl.Series("pafr_event", _residual(events["afr_event"], momentum))
        )
        stock = aggregate(events, "pafr_event")
        return _align(self.axis, stock)


def main(root=None):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_zyyx_conn
    connection = get_zyyx_conn()
    try:
        with DataPool(ROOT if root is None else root, asset="stock") as localdata:
            factor = PAFRFactor(PAFRConfig(), localdata=localdata, connection=connection)
            return run_history(factor, "2010-01-01", "2026-09-30", save=True)
    finally:
        connection.close()
        get_zyyx_conn.cache_clear()


if __name__ == "__main__":
    main()
