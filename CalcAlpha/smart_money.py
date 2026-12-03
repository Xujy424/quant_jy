"""聪明钱因子：按分钟评分排序，计算聪明钱 VWAP 与整体 VWAP 之比。"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history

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

    def calculate(self, asof, params, external=None):
        cfg, axis = params, self.axis
        end = axis.date_position(pd.Timestamp(asof).date())
        start = end - cfg.lookback_days + 1
        if start < 0:
            return np.full(axis.tick_count, np.nan, dtype=np.float32)

        # 先顺序读入原始窗口，再分块转 float64，避免网络盘跨列重复读页。
        fields = [self.localdata.read(f"m_essentials/{field}", end, start)
                  for field in ("close", "open", "volume", "amount")]
        result = np.full(axis.tick_count, np.nan, dtype=np.float32)
        for left in range(0, axis.tick_count, 128):
            right = min(left + 128, axis.tick_count)
            arrays = [np.asarray(field[:, :, left:right], dtype=float)
                      for field in fields]
            result[left:right] = self._window(*arrays, cfg)
        return result

    @staticmethod
    def _window(close, open_, volume, amount, cfg):
        """逐股独立的原始公式；分块不改变排序、门槛或有效样本。"""
        width = close.shape[-1]
        previous = np.empty_like(close)
        previous[:, 0] = open_[:, 0]
        previous[:, 1:] = close[:, :-1]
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

        bars = cfg.lookback_days * close.shape[1]
        smartness = smartness.reshape(bars, width)
        volume = volume.reshape(bars, width)
        amount = amount.reshape(bars, width)
        valid = (
            np.isfinite(smartness) & np.isfinite(volume) & (volume > 0) & np.isfinite(amount) & (amount > 0)
        )
        scores = np.where(valid, smartness, -np.inf)
        order = np.argsort(scores, axis=0)[::-1]
        sorted_volume = np.take_along_axis(np.where(valid, volume, 0.0), order, axis=0)
        sorted_amount = np.take_along_axis(np.where(valid, amount, 0.0), order, axis=0)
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
    main()
