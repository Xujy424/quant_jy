"""聪明钱因子：按分钟评分排序，计算聪明钱 VWAP 与整体 VWAP 之比。"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from CalcFactor.base.core import FactorBase
from CalcFactor.base.run import run_history

@dataclass(frozen=True)
class SmartMoneyConfig:
    lookback_days: int = 10
    smart_volume_share: float = 0.20


class SmartMoneyFactor(FactorBase):
    """评分 S=|分钟收益|/ln(股数)，Q=VWAPsmart/VWAPall。

    按原实现返回 Q，不乘方向符号；跨越成交量门槛的整根分钟线计入。
    """

    name = "smart_money"
    dependencies = (
        "m_essentials/open", "m_essentials/close",
        "m_essentials/volume", "m_essentials/amount",
    )

    def __init__(self, params, *, localdata, connection=None):
        super().__init__(params, localdata=localdata, connection=connection)
        self._days = {}

    def calculate(self, asof, params, external=None):
        cfg, axis = params, self.axis
        end = axis.date_position(pd.Timestamp(asof).date())
        start = end - cfg.lookback_days + 1
        if start < 0:
            return np.full(axis.tick_count, np.nan, dtype=np.float32)

        # 分钟收益每天独立计算，因此缓存日评分不会改变窗口内的公式。
        for day in list(self._days):
            if day < start or day > end:
                del self._days[day]
        missing = [day for day in range(start, end + 1) if day not in self._days]
        if missing:
            # 首次整段顺序读取；连续运行时只读取新增的一天。
            first, last = missing[0], missing[-1]
            fields = [self.localdata.read(f"m_essentials/{field}", last, first)
                      for field in ("close", "open", "volume", "amount")]
            for day in missing:
                arrays = [np.asarray(field[day - first], dtype=float) for field in fields]
                self._days[day] = self._prepare(*arrays)
        days = [self._days[day] for day in range(start, end + 1)]
        result = np.full(axis.tick_count, np.nan, dtype=np.float32)
        for left in range(0, axis.tick_count, 128):
            right = min(left + 128, axis.tick_count)
            arrays = [np.concatenate([day[k][:, left:right] for day in days])
                      for k in range(3)]
            result[left:right] = self._window(*arrays, cfg)
        return result

    @staticmethod
    def _prepare(close, open_, volume, amount):
        """计算单日分钟评分，保留原成交量单位及有效样本规则。"""
        previous = np.empty_like(close)
        previous[0] = open_[0]
        previous[1:] = close[:-1]
        minute_return = np.divide(
            close, previous,
            out=np.full_like(close, np.nan),
            where=np.isfinite(close) & np.isfinite(previous) & (previous > 0),
        ) - 1.0

        # 本地成交量单位为千股；评分取对数前必须还原为股。
        raw_volume = volume * 1000.0
        log_volume = np.log(raw_volume, where=raw_volume>1, out=np.full_like(raw_volume, np.nan))
        smartness = np.divide(
            np.abs(minute_return), log_volume,
            out=np.full_like(minute_return, np.nan),
            where=np.isfinite(minute_return) & np.isfinite(log_volume) & (log_volume > 0) & np.isfinite(amount) & (amount > 0),
        )

        valid = (
            np.isfinite(smartness) & np.isfinite(volume) & (volume > 0) & np.isfinite(amount) & (amount > 0)
        )
        return (np.where(valid, smartness, -np.inf),
                np.where(valid, volume, 0.0), np.where(valid, amount, 0.0))

    @staticmethod
    def _window(scores, volume, amount, cfg):
        """完整窗口排序，保留并列处理和跨越成交量门槛的整根分钟线。"""
        width = scores.shape[1]
        order = np.argsort(scores, axis=0)[::-1]
        sorted_volume = np.take_along_axis(volume, order, axis=0)
        sorted_amount = np.take_along_axis(amount, order, axis=0)
        total_volume = sorted_volume.sum(axis=0)
        cumulative_before = np.cumsum(sorted_volume, axis=0) - sorted_volume  #计算每个分钟加入之前，已经累计了多少成交量
        smart = cumulative_before < cfg.smart_volume_share * total_volume
        smart_volume = np.sum(np.where(smart, sorted_volume, 0.0), axis=0)
        smart_amount = np.sum(np.where(smart, sorted_amount, 0.0), axis=0)
        total_amount = sorted_amount.sum(axis=0)

        smart_vwap = np.divide(
            smart_amount, smart_volume,
            out=np.full(width, np.nan), where=smart_volume > 0,
        )
        all_vwap = np.divide(
            total_amount, total_volume,
            out=np.full(width, np.nan), where=total_volume > 0,
        )
        result = np.divide(
            smart_vwap, all_vwap,
            out=np.full(width, np.nan),
            where=np.isfinite(all_vwap) & (all_vwap > 0),
        )
        return result.astype(np.float32)


def main(root="Z:/"):
    """IDE 入口：保存指定历史区间的原始因子，逐日显示进度。"""
    from GetData import DataPool

    ROOT = Path(root)
    PARAMS = SmartMoneyConfig()
    with DataPool(ROOT, asset="stock") as localdata:
        factor = SmartMoneyFactor(PARAMS, localdata=localdata)
        # 更新所选区间的已有因子值，区间外数据保留。
        return run_history(factor, "2010-01-01", "2026-09-30", save=True)


if __name__ == "__main__":
    import os
    _LINUX_ROOT = Path("/data/shanghai/xujiayi/workflow/data")
    _WINDOWS_ROOT = Path("Z:/")
    ROOT = Path(
        os.environ.get(
            "RESEARCH_DATA_ROOT",
            _WINDOWS_ROOT if os.name == "nt" else _LINUX_ROOT,
        )
    )
    main(ROOT)
