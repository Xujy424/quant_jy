"""F22 recovery-minus-retreat variants."""
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine, run_factor


def cross_section_zscore(values):
    valid = np.isfinite(values)
    result = np.full(values.shape, np.nan, dtype=float)
    if valid.sum() < 3:
        return result
    clipped = np.clip(values[valid], *np.quantile(values[valid], [.01, .99]))
    std = clipped.std()
    if std > 0:
        result[valid] = (clipped - clipped.mean()) / std
    return result


class F22Factor(FactorBase):
    def __init__(self, params, *, localdata, connection=None, l2_root=None, metric="ORIG"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        self.reader = self.engine.reader
        if metric not in {"ORIG", "CORR", "BASE"}:
            raise ValueError("invalid F22 metric")
        self.metric = metric
        self.factor_id = f"F22.{metric}"
        self.name = f"hawkess_f22_{metric.lower()}"

    def calculate(self, asof, params, external=None):
        # 组合恢复强度与撤退率，得到当日截面值。
        recovery = np.full(self.axis.tick_count, np.nan)
        retreat = np.full(self.axis.tick_count, np.nan)
        base_retreat = np.full(self.axis.tick_count, np.nan)
        summary = self.reader.daily_summary(asof)
        if summary is None:
            return recovery

        for i, ticker in enumerate(self.axis.ticks):
            fit, _ = self.engine.fit_for(asof, ticker, params, model="cancel_add")
            events = summary.get(int(str(ticker).zfill(6)))
            if fit is None or events is None:
                continue
            a = fit.excitation
            recovery[i] = a[2, 0] - a[3, 1]
            buy_cancel = events.get((2, 1), (0, 0.))[0]
            buy_add = events.get((0, 1), (0, 0.))[0]
            sell_cancel = events.get((2, -1), (0, 0.))[0]
            sell_add = events.get((0, -1), (0, 0.))[0]
            retreat[i] = sell_cancel / max(sell_add, 1) - buy_cancel / max(buy_add, 1)

            full, _ = self.engine.fit_for(asof, ticker, params, model="add_trade_cancel")
            if full is not None:
                base_retreat[i] = (full.baseline[3] / max(full.baseline[1], 1e-12)
                                   - full.baseline[2] / max(full.baseline[0], 1e-12))

        if self.metric == "ORIG":
            result = recovery - retreat
        elif self.metric == "BASE":
            result = recovery - base_retreat
        else:
            result = cross_section_zscore(recovery) + cross_section_zscore(-retreat)
        return result.astype(np.float32)


# 统一入口，按交易日计算并按配置保存。
def main(root=None, start=None, end=None, *, save=True, l2_root=None, metric="ORIG", gpus=None):
    return run_factor(partial(F22Factor, metric=metric), root, start, end,
                      save=save, l2_root=l2_root, gpus=gpus, params=HawkessConfig())


if __name__ == "__main__":
    main(start="2024-01-01", end="2026-09-30", metric="ORIG")
