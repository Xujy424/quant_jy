"""F26 original and normalized order-flow absorption variants."""
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine, run_factor


class F26Absorption(FactorBase):
    model = "trade_price"

    def __init__(self, params, *, localdata, connection=None, l2_root=None,
                 metric="ORIG", side="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        if metric not in {"ORIG", "N"} or side not in {"B", "S", "D"}:
            raise ValueError("invalid F26 metric/side")
        self.metric, self.side = metric, side
        self.factor_id = f"F26.{metric}.{side}"
        self.name = f"hawkess_f26_{metric.lower()}_{side.lower()}"

    def value(self, fit, stream):
        a = fit.excitation
        _times, kinds, amounts, _sides, _duration = stream
        buy_net = a[2, 0] - a[3, 0]
        sell_net = a[3, 1] - a[2, 1]
        buy_amount = amounts[kinds == 0].sum()
        sell_amount = amounts[kinds == 1].sum()
        buy = buy_amount / buy_net if buy_net > 0 else np.nan
        sell = sell_amount / sell_net if sell_net > 0 else np.nan
        if self.metric == "N":
            buy, sell = np.log1p(buy), np.log1p(sell)
        return buy if self.side == "B" else sell if self.side == "S" else sell - buy

    def calculate(self, asof, params, external=None):
        # 用成交金额及净价格响应计算吸收比。
        values = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        for i, ticker in enumerate(self.axis.ticks):
            fit, stream = self.engine.fit_for(asof, ticker, params, model=self.model)
            if fit is not None:
                values[i] = self.value(fit, stream)
        return values


# 统一入口，按交易日计算并按配置保存。
def main(root=None, start=None, end=None, *, save=True, l2_root=None,
         metric="ORIG", side="D", gpus=None):
    return run_factor(partial(F26Absorption, metric=metric, side=side),
                      root, start, end, save=save, l2_root=l2_root, gpus=gpus, params=HawkessConfig())


if __name__ == "__main__":
    main(start="2024-01-01", end="2026-09-30", metric="N", side="D")
