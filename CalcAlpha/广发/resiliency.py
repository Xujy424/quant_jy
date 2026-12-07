"""广发高频弹性因子：日内等间隔价格 HP 分解 + FFT 恢复速度。"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl
from scipy.linalg import cholesky_banded, cho_solve_banded

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history


@dataclass(frozen=True)
class ResiliencyConfig:
    hp_lambda: float = 1600.0
    min_coverage: float = 0.8

    def __post_init__(self):
        if not np.isfinite(self.hp_lambda) or self.hp_lambda <= 0:
            raise ValueError("hp_lambda 必须为有限正数")
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage 必须在 (0, 1] 内")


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

    p = prices[:, good]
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


def _minute_prices(folder, axis):
    """逐笔成交压缩为分钟 VWAP，仅扫描必要列，避免逐笔全量落内存。"""
    paths = [folder / f"{exchange}cj.pq" for exchange in ("sh", "sz")]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Level2 成交文件缺失: " + ", ".join(missing))

    # TransactTime 为预处理后的 Time/Datetime 类型；排除集合竞价。
    t = pl.col("TransactTime")
    minute = t.dt.hour().cast(pl.Int32) * 60 + t.dt.minute().cast(pl.Int32)
    price, qty = pl.col("Price").cast(pl.Float64), pl.col("OrderQty").cast(pl.Float64)
    scans = [pl.scan_parquet(path)
             .filter(pl.col("Side").is_in([1, -1]) & price.is_finite() & qty.is_finite()
                     & (price > 0) & (qty > 0))
             .select("SecurityID", minute.alias("minute"),
                     (price * qty).alias("amount"), qty.alias("qty"))
             .filter(pl.col("minute").is_between(570, 689)
                     | pl.col("minute").is_between(780, 896))
             for path in paths]
    bars = (pl.concat(scans)
            .group_by("SecurityID", "minute")
            .agg((pl.col("amount").sum() / pl.col("qty").sum()).alias("price"))
            .with_columns(pl.col("SecurityID").cast(pl.String).str.pad_start(6, "0"))
            .collect(engine="streaming"))

    # 上午 120 分钟、下午 117 分钟，分别建模避免午间跳空污染频谱。
    morning = np.full((120, axis.tick_count), np.nan)
    afternoon = np.full((117, axis.tick_count), np.nan)
    cols = np.fromiter((axis._tick_positions.get(tick, -1) for tick in bars["SecurityID"]),
                       dtype=np.intp, count=len(bars))
    mins = bars["minute"].to_numpy()
    values = bars["price"].to_numpy()
    for matrix, start in ((morning, 570), (afternoon, 780)):
        rows = mins - start
        keep = (cols >= 0) & (rows >= 0) & (rows < len(matrix))
        matrix[rows[keep], cols[keep]] = values[keep]
    return morning, afternoon


class ResiliencyFactor(FactorBase):
    name = "resiliency"
    dependencies = ()

    def calculate(self, asof, params, external=None):
        """收盘后计算当日原始弹性值，行业中性化等交由检测框架。"""
        root = Path(self.localdata.root) / self.localdata.asset / "l2" / "proc" 
        folder = root / pd.Timestamp(asof).strftime("%Y%m%d")
        morning, afternoon = _minute_prices(folder, self.axis)
        am = _session_speed(morning, params)
        pm = _session_speed(afternoon, params)
        # 两段均有效才保留；按连续交易时长加权，不对缺失段补零。
        return ((120 * am + 117 * pm) / 237).astype(np.float32)


def main(root=None, start=None, end=None, *, save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT

    with DataPool(ROOT if root is None else root, asset="stock") as localdata:
        # 未指定日期时，仅运行本地轴与 Level2 文件日期的交集范围。
        l2 = Path(localdata.root) / localdata.asset / "l2" / "proc" 
        days = sorted(p.name for p in l2.iterdir()
                      if p.is_dir() and len(p.name) == 8 and p.name.isdigit())
        if not days:
            raise FileNotFoundError(f"未发现 YYYYMMDD 数据目录: {l2}")
        start = start if start is not None else pd.Timestamp(days[0]).date()
        end = end if end is not None else pd.Timestamp(days[-1]).date()
        factor = ResiliencyFactor(ResiliencyConfig(), localdata=localdata)
        return run_history(factor, start, end, save=save)


if __name__ == "__main__":
    main()
