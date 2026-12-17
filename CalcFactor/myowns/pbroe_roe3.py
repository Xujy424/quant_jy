"""历史 ROE 三域估值残差，值越大越便宜。

严格过去 12 个月末的截面 z(ROETTM) 均值决定等人数三域；不足
12 期使用已有历史，无历史时使用当日 z(ROETTM)。各域使用当日
原始 ROETTM 拟合 ln(PBLF)，输出预测 ln(PB) 减实际 ln(PB)。

不做缩尾、异常值变换、行业市值中性化或最终标准化。历史 ROE 的
截面标准化是分域定义的一部分，仍然保留。ROETTM 须按公告日对齐。
本版本取消了回归前缩尾，与研究报告的完整处理口径存在差异。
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
class PBROEROE3Config:
    pb_field: str = "fundamental/valuation/pb_lf"
    roe_field: str = "fundamental/profit/roe_ttm"


def _zscore(values):
    scale = values.std(ddof=0)
    return (values - values.mean()) / scale if scale > 0 else np.zeros_like(values)


class PBROEROE3(FactorBase):
    name = "pbroe_roe3"
    dependencies = ("fundamental/valuation/pb_lf", "fundamental/profit/roe_ttm")

    def __init__(self, params, *, localdata, connection=None):
        super().__init__(params, localdata=localdata, connection=connection)
        self._history = {}
        self._cache_params = None
        months = np.asarray(self.axis.trade_dates).astype("datetime64[M]")
        self._month_ends = np.flatnonzero(months[:-1] != months[1:])

    def _snapshot(self, row, params):
        pb = np.asarray(self.localdata.read(params.pb_field, int(row)), dtype=float)
        roe = np.asarray(self.localdata.read(params.roe_field, int(row)), dtype=float)
        valid = np.isfinite(pb) & (pb > 0) & np.isfinite(roe)
        ids = np.flatnonzero(valid)
        z = np.full(self.axis.tick_count, np.nan)
        if len(ids):
            z[ids] = _zscore(roe[ids])
        return ids, roe[ids], np.log(pb[ids]), z

    def calculate(self, asof, params, external=None):
        if params != self._cache_params:
            self._history.clear()
            self._cache_params = params
        row = self.axis.date_position(asof)
        # 严格早于当日；月末当天也不将本月计入历史均值。
        end = np.searchsorted(self._month_ends, row, side="left")
        history_rows = self._month_ends[max(0, end - 12):end]
        keep = set(history_rows.tolist())
        for old in list(self._history):
            if old not in keep:
                del self._history[old]
        ids, x, y, current_z = self._snapshot(row, params)
        out = np.full(self.axis.tick_count, np.nan)
        if len(ids) < 6:
            return out  # 至少保证每域两个样本。
        total = np.zeros(len(ids))
        count = np.zeros(len(ids), dtype=int)
        for r in history_rows:
            if r not in self._history:
                self._history[r] = self._snapshot(r, params)[3]
            z = self._history[r][ids]
            valid = np.isfinite(z)
            total[valid] += z[valid]
            count[valid] += 1
        coordinate = current_z[ids].copy()
        np.divide(total, count, out=coordinate, where=count > 0)
        # 并列值沿股票轴稳定拆分，三域样本数最多相差一只。
        for group in np.array_split(np.argsort(coordinate, kind="stable"), 3):
            # 对自变量中心化、缩放只改善数值条件，不改变 OLS 拟合空间。
            xx = _zscore(x[group])
            design = np.column_stack((np.ones(len(group)), xx))
            coef = np.linalg.lstsq(design, y[group], rcond=None)[0]
            out[ids[group]] = design @ coef - y[group]
        return out


def main(root=None, start="2010-01-01", end=None, *, save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT

    with DataPool(ROOT if root is None else root, asset="stock") as pool:
        factor = PBROEROE3(PBROEROE3Config(), localdata=pool)
        return run_history(factor, start, pool.axis.trade_dates[-1] if end is None else end,
                           save=save)


if __name__ == "__main__":
    main()
