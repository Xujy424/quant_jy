"""《高频资金流分布因子的构建》第 2—4 页：SIGN 二十日峰度因子。

SIGN=sign(大单主动买入金额-大单主动卖出金额)。剔除零值后合并
二十日分钟样本，求总体超额峰度，再截面回归同期收益取残差。
SIGN 仅取 ±1，可由正负计数精确求矩，无需缓存全部分钟数据。
研报未明确峰度估计和涨跌停过滤细节；采用总体超额峰度，涨跌停
分钟通过显式有效掩码剔除。不使用 high==low 代替涨跌停判定。
输入必须为分钟大单主动资金流，不能用日资金流或总成交量替代。
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history


@dataclass(frozen=True)
class FlowDistributionConfig:
    buy_field: str
    sell_field: str
    valid_field: str  # 同形状分钟掩码：1=可用且非涨跌停，0=剔除。
    lookback_days: int = 20
    first_minute: int = 1
    price_field: str = "d_essentials/close_ratio_adj"

    def __post_init__(self):
        if not all((self.buy_field, self.sell_field, self.valid_field)):
            raise ValueError("须指定分钟大单主动买入、卖出及有效分钟掩码字段")
        if self.lookback_days < 1 or self.first_minute < 0:
            raise ValueError("窗口必须为正，first_minute 不能为负")


class MoneyFlowDistribution(FactorBase):
    name = "ky_money_flow_distribution"

    def __init__(self, params, *, localdata, connection=None):
        super().__init__(params, localdata=localdata, connection=connection)
        self._days = {}
        self._config = None

    def calculate(self, asof, params, external=None):
        end = self.axis.date_position(asof)
        start = end - params.lookback_days + 1
        if start < 1:  # 二十日收益需要窗口起点之前的收盘价。
            return np.full(self.axis.tick_count, np.nan)
        if params != self._config:
            self._days.clear()
            self._config = params
        for day in list(self._days):
            if not start <= day <= end:
                del self._days[day]
        for day in range(start, end + 1):
            if day in self._days:
                continue
            buy, sell, mask = [np.asarray(self.localdata.read(field, day), dtype=float)
                               for field in (params.buy_field, params.sell_field, params.valid_field)]
            if buy.ndim != 2 or buy.shape != sell.shape or buy.shape != mask.shape:
                raise ValueError("资金流与有效掩码须为同形状的分钟×股票矩阵")
            buy, sell, mask = [a[params.first_minute:] for a in (buy, sell, mask)]
            valid = (np.isfinite(buy) & np.isfinite(sell) & (buy >= 0)
                     & (sell >= 0) & (mask == 1) & (buy != sell))
            self._days[day] = (np.sum(valid & (buy > sell), axis=0), valid.sum(axis=0))
        positive, count = np.sum([self._days[day] for day in range(start, end + 1)], axis=0)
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


def main(buy_field, sell_field, valid_field, root="Z:/"):
    """填入实际分钟字段后运行，不猜测或自动降级资金流口径。"""
    from GetData import DataPool
    params = FlowDistributionConfig(buy_field, sell_field, valid_field)
    with DataPool(root, asset="stock") as localdata:
        factor = MoneyFlowDistribution(params, localdata=localdata)
        return run_history(factor, "2010-01-01", "2026-09-30", save=True)


if __name__ == "__main__":
    # 本地尚无这三个分钟字段；接入实际数据后在此填写。
    main(buy_field="", sell_field="", valid_field="")
