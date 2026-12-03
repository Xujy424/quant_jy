"""本地因子示例：只实现 calculate，无需实现外部取数 fetch。

使用方式（localdata 为已创建的 DataPool）：
    factor = Momentum(MomentumParams(window=20), localdata=localdata)
    values = factor("2026-09-30")
    temporary = MomentumParams(window=60)
    values = factor("2026-09-30", params=temporary)
"""
from dataclasses import dataclass
import numpy as np
from .core import FactorBase


@dataclass(frozen=True)
class MomentumParams:
    window: int = 20
    field: str = "d_essentials/close"

    def __post_init__(self):
        if not isinstance(self.window, int) or isinstance(self.window, bool) or self.window < 1:
            raise ValueError("window 必须为正整数")


class Momentum(FactorBase):
    """过去 window 个交易日的价格涨幅，需读取 window+1 个价格。"""
    name = "momentum"

    def calculate(self, asof, params, external=None):
        """直接读取本地价格；self.axis 始终引用 self.localdata.axis。

        本地因子不使用 external，但保留该参数以匹配基类接口。
        """
        result = np.full(self.axis.tick_count, np.nan)
        row = self.axis.date_position(asof)
        if row < params.window:
            return result  # 历史不足不缩短窗口。
        prices = np.asarray(self.localdata.read(
            params.field, row, start_date=row - params.window,
        ))  # DataPool.read 已按有效股票轴截取。
        valid = np.isfinite(prices[0]) & np.isfinite(prices[-1]) & (prices[0] != 0)
        np.divide(prices[-1], prices[0], out=result, where=valid)
        return result - 1
