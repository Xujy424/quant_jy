"""广发高频弹性因子：日内等间隔价格 HP 分解 + FFT 恢复速度。"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history


@dataclass(frozen=True)
class ResiliencyConfig:
    hp_lambda: float = 1600.0
    min_coverage: float = 0.8
    # 默认 241 行：09:30 集合竞价，09:31–11:30、13:01–15:00 为分钟结束标签。
    am_start: int = 1
    pm_start: int = 121

    def __post_init__(self):
        if not np.isfinite(self.hp_lambda) or self.hp_lambda <= 0:
            raise ValueError("hp_lambda 必须为有限正数")
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage 必须在 (0, 1] 内")
        if self.am_start < 0 or self.pm_start < self.am_start + 120:
            raise ValueError("分钟切片位置无效")


@lru_cache(maxsize=8)
def _hp_cholesky(n, lam):
    """I + λD'D 为对称正定五对角矩阵；仅缓存三个上对角带。"""
    band = np.zeros((3, n), dtype=np.float64)
    band[2] = 1.0
    # D 的每一行为 [1, -2, 1]；直接累加 D'D 的三个上对角带。
    band[2, :-2] += lam
    band[2, 1:-1] += 4 * lam
    band[2, 2:] += lam
    band[1, 1:-1] -= 2 * lam
    band[1, 2:] -= 2 * lam
    band[0, 2:] = lam
    return cholesky_banded(band, lower=False, check_finite=False)


def _session_speed(prices, cfg):
    """分钟 × 股票；仅对完整度达标且首分钟有效的股票计算。"""
    n, m = prices.shape
    out = np.full(m, np.nan)
    valid = np.isfinite(prices) & (prices > 0)
    good = valid[0] & (valid.sum(axis=0) >= np.ceil(n * cfg.min_coverage))
    if not good.any():
        return out

    p = np.asarray(prices[:, good], dtype=np.float64)
    mask = valid[:, good]
    # 无成交分钟只沿当段交易时间向前填充，不跨午休、不向后填充。
    idx = np.maximum.accumulate(np.where(mask, np.arange(n)[:, None], 0), axis=0)
    p = np.log(np.take_along_axis(p, idx, axis=0))
    p -= p[0].copy()  # 消除常数水平，提高数值稳定性；不改变 HP 残差。

    trend = cho_solve_banded((_hp_cholesky(n, cfg.hp_lambda), False), p,
                             check_finite=False)
    z = p - trend
    # 研报口径：正频率振幅统一乘 2/N（含 Nyquist），再乘频率取均值。
    amplitude = np.abs(np.fft.rfft(z, axis=0)[1:]) * (2.0 / n)
    freq = np.fft.rfftfreq(n)[1:]
    out[good] = freq @ amplitude / len(freq)
    return out


class ResiliencyFactor(FactorBase):
    name = "resiliency"
    dependencies = ("m_essentials/amount", "m_essentials/volume")

    def calculate(self, asof, params, external=None):
        """由分钟成交额和成交量构造 VWAP，无需扫描逐笔成交。"""
        amount, volume = (
            np.asarray(self.localdata.read(field, asof, copy=False))
            for field in self.dependencies
        )
        if amount.shape != volume.shape:
            raise ValueError("分钟成交额与成交量形状不一致")
        # 单位的固定倍数在对数 HP 分解中抵消，无需额外换算。
        valid = (np.isfinite(amount) & (amount > 0)
                 & np.isfinite(volume) & (volume > 0))
        prices = np.divide(amount, volume, dtype=np.float64,
                           out=np.full(amount.shape, np.nan), where=valid)
        if prices.ndim != 2 or prices.shape[1] != self.axis.tick_count:
            raise ValueError(f"分钟 VWAP 形状异常: {prices.shape}")
        a, b = params.am_start, params.pm_start
        if prices.shape[0] < b + 117:
            raise ValueError("分钟 VWAP 长度不足，请检查分钟时间轴")
        # 上午 120 分钟、下午 117 分钟；排除开盘和收盘集合竞价。
        am = _session_speed(prices[a:a + 120], params)
        pm = _session_speed(prices[b:b + 117], params)
        return ((120 * am + 117 * pm) / 237).astype(np.float32)


def main(root=None, start=None, end=None, *, save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT

    with DataPool(ROOT if root is None else root, asset="stock") as localdata:
        dates = localdata.axis.trade_dates
        start = dates[0] if start is None else start
        end = dates[-1] if end is None else end
        factor = ResiliencyFactor(ResiliencyConfig(), localdata=localdata)
        return run_history(factor, start, end, save=save)


if __name__ == "__main__":
    main(start="2024-01-01", end="2026-09-30")
