"""本地 DataPool 动量因子示例；数据库取数可直接继承 DataSource。"""
from dataclasses import dataclass
import numpy as np
from .core import DataPoolSource, FactorBase


@dataclass(frozen=True)
class MomentumParams:
    window: int = 20
    field: str = "d_essentials/close"

    def __post_init__(self):
        if self.window < 1:
            raise ValueError("window 必须为正数")


class MomentumSource(DataPoolSource):
    def fetch(self, asof, params):
        row = self.axis.date_position(asof)
        if row < params.window:
            return None  # 历史不足时返回空输入，不缩短窗口。
        return np.asarray(self.pool.read(params.field, row, start_date=row-params.window))[:, :self.axis.tick_count]


class Momentum(FactorBase):
    name = "momentum"

    def compute(self, data, params):
        if data is None:
            return np.full(self.source.axis.tick_count, np.nan)
        valid = np.isfinite(data[0]) & np.isfinite(data[-1]) & (data[0] != 0)
        result = np.full(data.shape[1], np.nan)
        np.divide(data[-1], data[0], out=result, where=valid)
        return result - 1
