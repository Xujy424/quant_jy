"""PB—ROE 变化的行业分位估值：默认比较 63 个交易日前。

保留原 10%、50%、90% 分位拟合、行业收缩和预测排序规则。
当期行业决定分组；分位间距不超过 1e-8 时保留 NaN。
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
from numba import njit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history

@dataclass(frozen=True)
class DeltaPBROEConfig:
    pb_field: str = "fundamental/valuation/pb_lf"
    roe_field: str = "fundamental/profit/roe_ttm"
    industry_field: str = "industry/industry"
    lag: int = 63

    def __post_init__(self):
        if not isinstance(self.lag, (int, np.integer)) or isinstance(self.lag, bool) or self.lag < 1:
            raise ValueError("lag 必须为正整数交易日数")


@njit(cache=True)
def _loss_gradient(x, y, a, b, q, e):
    """平滑分位损失及其梯度、Hessian，与原求解步骤一致。"""
    f = g0 = g1 = h00 = h01 = h11 = 0.0
    for i in range(len(x)):
        r = y[i] - a - b * x[i]
        z = np.sqrt(r * r + e * e)
        f += 0.5 * z + (q - 0.5) * r
        d = 0.5 * r / z + q - 0.5
        w = 0.5 * e * e / (z * z * z)
        g0 -= d
        g1 -= d * x[i]
        h00 += w
        h01 += w * x[i]
        h11 += w * x[i] * x[i]
    return (f, g0, g1, h00, h01, h11)

@njit(cache=True)
def _objective(x, y, a, b, q, e):
    f = 0.0
    for i in range(len(x)):
        r = y[i] - a - b * x[i]
        f += 0.5 * np.sqrt(r * r + e * e) + (q - 0.5) * r
    return f

@njit(cache=True)
def _fit_global(x, y, q, a, b):
    for e in (0.06, 0.009, 0.001):
        for it in range(25):
            f, g0, g1, h00, h01, h11 = _loss_gradient(x, y, a, b, q, e)
            h00 += 1e-05
            h11 += 1e-05
            det = h00 * h11 - h01 * h01
            da = (h11 * g0 - h01 * g1) / det
            db = (h00 * g1 - h01 * g0) / det
            if abs(da) + abs(db) < 1e-07:
                break
            step = 1.0
            for ls in range(24):
                aa = a - step * da
                bb = b - step * db
                if _objective(x, y, aa, bb, q, e) <= f - 0.0001 * step * (g0 * da + g1 * db):
                    a = aa
                    b = bb
                    break
                step *= 0.5
            if step < 1e-06:
                break
    return (a, b)

@njit(cache=True)
def _fit_industry(x, y, q, a0, b0, la, lb):
    a, b = (a0, b0)
    for e in (0.04, 0.004, 0.001):
        for it in range(18):
            f, g0, g1, h00, h01, h11 = _loss_gradient(x, y, a, b, q, e)
            f += la * (a - a0) ** 2 + lb * (b - b0) ** 2
            g0 += 2 * la * (a - a0)
            g1 += 2 * lb * (b - b0)
            h00 += 2 * la
            h11 += 2 * lb
            det = h00 * h11 - h01 * h01
            da = (h11 * g0 - h01 * g1) / det
            db = (h00 * g1 - h01 * g0) / det
            if abs(da) + abs(db) < 1e-06:
                break
            step = 1.0
            for ls in range(20):
                aa = a - step * da
                bb = b - step * db
                if _objective(x, y, aa, bb, q, e) + la * (aa - a0) ** 2 + lb * (bb - b0) ** 2 <= f - 0.0001 * step * (g0 * da + g1 * db):
                    a, b = (aa, bb)
                    break
                step *= 0.5
            if step < 1e-05:
                break
    return (a, b)

@njit(cache=True)
def _daily_qstd(pb, prior_pb, roe, prior_roe, industry):
    """只拟合一个交易日，避免构造和复制整段历史矩阵。"""
    out = np.full(pb.shape, np.nan, np.float32)
    valid = (np.isfinite(pb) & (pb > 0) & np.isfinite(prior_pb) & (prior_pb > 0)
             & np.isfinite(roe) & np.isfinite(prior_roe) & (industry >= 0) & (industry <= 30))
    ids = np.flatnonzero(valid)
    if len(ids) < 100:
        return out
    y = np.log(pb[ids].astype(np.float64)) - np.log(prior_pb[ids].astype(np.float64))
    x = roe[ids].astype(np.float64) - prior_roe[ids].astype(np.float64)
    groups = industry[ids]
    lo, hi = np.quantile(x, np.array([.01, .99]))
    x = np.minimum(np.maximum(x, lo), hi)
    x = (x - np.median(x)) / max(x.std(), 1e-6)
    base = np.empty((3, 2))
    a, b = np.median(y), 0.
    for j in range(3):
        a, b = _fit_global(x, y, (.1, .5, .9)[j], a, b)
        base[j, 0], base[j, 1] = a, b
    for group in range(31):
        loc = np.flatnonzero(groups == group)
        if not len(loc):
            continue
        xh, yh = x[loc], y[loc]
        coef = np.empty((3, 2))
        for j in range(3):
            a, b = _fit_industry(xh, yh, (.1, .5, .9)[j], base[j, 0], base[j, 1], 5., 10.)
            coef[j, 0], coef[j, 1] = a, b
        for k in range(len(loc)):
            prediction = np.sort(coef[:, 0] + coef[:, 1] * xh[k])
            spread = prediction[2] - prediction[0]
            if spread > 1e-8:
                out[ids[loc[k]]] = (prediction[1] - yh[k]) / spread
    return out

class DeltaPBROEQSTD(FactorBase):
    name = "delta_pbroe_qstd"

    def calculate(self, asof, params, external=None):
        row = self.axis.date_position(asof)
        if row < params.lag:
            return np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        pb = self.localdata.read(params.pb_field, row)
        prior_pb = self.localdata.read(params.pb_field, row - params.lag)
        roe = self.localdata.read(params.roe_field, row)
        prior_roe = self.localdata.read(params.roe_field, row - params.lag)
        industry = self.localdata.read(params.industry_field, row)
        return _daily_qstd(pb, prior_pb, roe, prior_roe, industry)


def main(root=None):
    from GetData import DataPool
    from UpdateData.config import ROOT
    with DataPool(ROOT if root is None else root, asset="stock") as localdata:
        factor = DeltaPBROEQSTD(DeltaPBROEConfig(), localdata=localdata)
        return run_history(factor, "2010-01-01", "2026-09-30", save=True)


if __name__ == "__main__":
    main()
