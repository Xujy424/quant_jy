"""行业 PB—ROE 分位估值：正值表示相对便宜。

保留原 19 个分位点、全市场到行业的收缩、逐股预测排序及分母下限。
只读取当日数据；Numba 首次调用需要编译，后续调用复用编译缓存。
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
class PBROEConfig:
    pb_field: str = "fundamental/valuation/pb_lf"
    roe_field: str = "fundamental/profit/roe_ttm"
    industry_field: str = "industry/industry"


@njit(cache=True)
def _loss_gradient(x, y, a, b, q, e):
    """平滑分位损失及其梯度、Hessian；不启用 fastmath。"""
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
def _daily_qstd(pb, roe, industry):
    """不足 100 个有效 PB/ROE 样本时不拟合，行业代码保持原 0—30。"""
    out = np.full(pb.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(pb) & (pb > 0) & np.isfinite(roe)
    ids = np.flatnonzero(ok)
    if len(ids) < 100:
        return out
    xx = roe[ok].astype(np.float64)
    y = np.log(pb[ok].astype(np.float64))
    g = industry[ok]
    lo, hi = np.quantile(xx, np.array([0.01, 0.99]))
    x = np.minimum(np.maximum(xx, lo), hi)
    x = (x - np.median(x)) / max(x.std(), 1e-06)
    base = np.empty((19, 2))
    a, b = (np.median(y), 0.0)
    for j in range(19):
        a, b = _fit_global(x, y, (j + 1) / 20, a, b)
        base[j, 0], base[j, 1] = (a, b)
    for h in range(31):
        loc = np.flatnonzero(g == h)
        if len(loc) == 0:
            continue
        xh, yh = (x[loc], y[loc])
        coef = np.empty((19, 2))
        for j in range(19):
            a, b = _fit_industry(xh, yh, (j + 1) / 20, base[j, 0], base[j, 1], 5.0, 10.0)
            coef[j, 0], coef[j, 1] = (a, b)
        for k in range(len(loc)):
            pred = np.sort(coef[:, 0] + xh[k] * coef[:, 1])
            out[ids[loc[k]]] = (pred[9] - yh[k]) / max(pred[17] - pred[1], 1e-08)
    return out

class PBROEQSTD(FactorBase):
    name = "pbroe_qstd"

    def calculate(self, asof, params, external=None):
        row = self.axis.date_position(asof)
        pb = self.localdata.read(params.pb_field, row)
        roe = self.localdata.read(params.roe_field, row)
        industry = self.localdata.read(params.industry_field, row)
        return _daily_qstd(pb, roe, industry)


def main(root=None):
    from GetData import DataPool
    from UpdateData.config import ROOT
    with DataPool(ROOT if root is None else root, asset="stock") as localdata:
        factor = PBROEQSTD(PBROEConfig(), localdata=localdata)
        return run_history(factor, "2010-01-01", "2026-09-30", save=True)


if __name__ == "__main__":
    main()
