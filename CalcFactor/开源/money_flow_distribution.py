"""《高频资金流分布因子的构建》第 2—4 页：SIGN 二十日峰度因子。

SIGN=sign(大单主动买入金额-大单主动卖出金额)。剔除零值后合并
二十日分钟样本，求总体超额峰度，再截面回归同期收益取残差。
SIGN 仅取 ±1，可由正负计数精确求矩，无需缓存全部分钟数据。
研报未明确峰度估计和涨跌停过滤细节；采用总体超额峰度，并根据
分钟高低价与实际涨跌停价剔除触板分钟。不用 high==low 代替涨跌停。
L2 沿用旧 active_large 口径：还原委托金额至少 30 万元，包含超大单；
按主动方订单号关联成交，使用实际成交金额聚合，而非委托金额。
连续竞价取 (09:30,11:30]、[13:00,14:57)，排除集合竞价。
"""
from dataclasses import dataclass
from pathlib import Path
import sys
from datetime import time
import numpy as np
import polars as pl

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history


@dataclass(frozen=True)
class FlowDistributionConfig:
    lookback_days: int = 20
    large_lower: float = 300_000.0  # 沿用旧 active_large 口径，包含超大单。
    price_field: str = "d_essentials/close_ratio_adj"

    def __post_init__(self):
        if self.lookback_days < 1 or self.large_lower <= 0:
            raise ValueError("窗口和大单委托金额门槛必须为正")


class MoneyFlowDistribution(FactorBase):
    name = "ky_money_flow_distribution"

    def __init__(self, params, *, localdata, connection=None, l2_root=None):
        super().__init__(params, localdata=localdata, connection=connection)
        self.l2_root = Path(l2_root) if l2_root else Path(localdata.root) / localdata.asset / "l2"
        self._days = {}
        self._config = None

    def _daily_counts(self, day, params):
        """Polars 连接还原委托与主动成交，聚合每分钟大单主动买卖金额。"""
        date = str(self.axis.trade_dates[day]).replace("-", "")[:8]
        folder = self.l2_root / "proc" / date
        paths = [folder / f"{exchange}{kind}.pq" for exchange in ("sh", "sz") for kind in ("wt", "cj")]
        if not all(path.is_file() for path in paths):
            # 整日或单市场缺失时不伪造零资金流，整个窗口保持缺失。
            return np.full((2, self.axis.tick_count), np.nan)
        positions = pl.DataFrame({"SecurityID": np.asarray(self.axis.ticks, dtype=np.int64),
                                  "position": np.arange(self.axis.tick_count)})
        scans = []
        for exchange in ("sh", "sz"):
            clock = pl.col("TransactTime")
            continuous = (clock.is_between(time(9, 30), time(11, 30), closed="right")
                          | clock.is_between(time(13), time(14, 57), closed="left"))
            # 分钟使用右端时间戳：09:30:01—09:31:00 属于 09:31。
            minute = clock.dt.hour().cast(pl.Int32) * 60 + clock.dt.minute().cast(pl.Int32)
            minute += ((clock.dt.second() > 0) | (clock.dt.nanosecond() > 0)).cast(pl.Int32)
            index = pl.when(minute <= 690).then(minute - 570).otherwise((minute - 780).clip(1, 120) + 120)
            keys = ["ChannelNo", "SecurityID", "ApplSeqNum", "Side"]
            orders = (pl.scan_parquet(folder / f"{exchange}wt.pq")
                      .filter((pl.col("Price") * pl.col("OrderQty")) >= params.large_lower)
                      .select(*keys[:-1], pl.col("Side").cast(pl.Int8)))
            trades = (pl.scan_parquet(folder / f"{exchange}cj.pq")
                      .filter(continuous & pl.col("Side").is_in([1, -1])
                              & pl.col("Price").is_finite() & (pl.col("Price") > 0) & (pl.col("OrderQty") > 0))
                      .select("ChannelNo", "SecurityID",
                              pl.when(pl.col("Side") == 1).then(pl.col("BidApplSeqNum"))
                              .otherwise(pl.col("OfferApplSeqNum")).alias("ApplSeqNum"),
                              pl.col("Side").cast(pl.Int8), index.alias("minute"),
                              (pl.col("Price") * pl.col("OrderQty")).alias("amount"))
                      .join(orders, on=keys, how="semi")
                      .group_by("SecurityID", "minute")
                      .agg(pl.when(pl.col("Side") == 1).then(pl.col("amount")).otherwise(0.).sum().alias("buy"),
                           pl.when(pl.col("Side") == -1).then(pl.col("amount")).otherwise(0.).sum().alias("sell")))
            # 沪深依次扫描；半连接只筛选订单，不复制右表也不放大重复键。
            scans.append(trades.join(positions.lazy(), on="SecurityID", how="inner")
                         .collect(engine="streaming"))
        frame = pl.concat(scans)
        counts = np.zeros((2, self.axis.tick_count), dtype=float)
        if frame.is_empty():
            return counts
        stock = frame["position"].to_numpy()
        minute = frame["minute"].to_numpy()
        high, low = [np.asarray(self.localdata.read(f"m_essentials/{field}", day), dtype=float)
                     for field in ("high", "low")]
        upper, lower = [np.asarray(self.localdata.read(f"basic/price_{field}", day), dtype=float)
                        for field in ("ceil", "floor")]
        # 研报未细化涨跌停分钟定义：此处排除触及任一涨跌停价的分钟。
        # 四舍五入到分，避免本地 float32 价格在边界上误判。
        hi, lo = np.round(high[minute, stock], 2), np.round(low[minute, stock], 2)
        buy, sell = frame["buy"].to_numpy(), frame["sell"].to_numpy()
        valid = (np.isfinite(hi) & np.isfinite(lo) & (lo > 0) & np.isfinite(upper[stock])
                 & np.isfinite(lower[stock]) & (hi < np.round(upper[stock], 2))
                 & (lo > np.round(lower[stock], 2)) & (buy != sell))
        counts[0] = np.bincount(stock[valid & (buy > sell)], minlength=self.axis.tick_count)
        counts[1] = np.bincount(stock[valid], minlength=self.axis.tick_count)
        return counts

    def fetch(self, asof, params):
        end = self.axis.date_position(asof)
        start = end - params.lookback_days + 1
        if start < 1:
            return None
        if params != self._config:
            self._days.clear()
            self._config = params
        for day in list(self._days):
            if not start <= day <= end:
                del self._days[day]
        for day in range(start, end + 1):
            if day not in self._days:
                self._days[day] = self._daily_counts(day, params)
        return np.sum([self._days[day] for day in range(start, end + 1)], axis=0)

    def calculate(self, asof, params, external=None):
        if external is None:
            return np.full(self.axis.tick_count, np.nan)
        end = self.axis.date_position(asof)
        start = end - params.lookback_days + 1
        positive, count = external
        mean = np.divide(2 * positive - count, count,
                         out=np.full(self.axis.tick_count, np.nan), where=count > 0)
        # 对 ±1 分布：超额峰度 = 4*m²/(1-m²)-2；常量序列无定义。
        variance = 1 - mean * mean
        kurtosis = np.divide(4 * mean * mean, variance,
                             out=np.full_like(mean, np.nan), where=(count >= 4) & (variance > 0)) - 2
        previous = np.asarray(self.localdata.read(params.price_field, start - 1), dtype=float)
        current = np.asarray(self.localdata.read(params.price_field, end), dtype=float)
        returns = np.divide(current, previous, out=np.full_like(previous, np.nan),
                            where=np.isfinite(previous) & (previous > 0)) - 1
        valid = np.isfinite(kurtosis) & np.isfinite(returns)
        result = np.full(self.axis.tick_count, np.nan)
        if valid.sum() >= 3:
            design = np.column_stack((np.ones(valid.sum()), returns[valid]))
            beta = np.linalg.lstsq(design, kurtosis[valid], rcond=None)[0]
            result[valid] = kurtosis[valid] - design @ beta
        return result


def main(root="Z:/"):
    from GetData import DataPool
    with DataPool(root, asset="stock") as localdata:
        factor = MoneyFlowDistribution(FlowDistributionConfig(), localdata=localdata)
        return run_history(factor, "2010-01-01", "2026-09-30", save=True)


if __name__ == "__main__":
    main()

