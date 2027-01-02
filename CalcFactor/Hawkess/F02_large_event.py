"""Hawkes large-event persistence family (O/T/C/R).

This single script handles event-size and side variants. ``family`` selects
large passive orders (O), aggressive trades (T), large cancels continuing as
cancels (C), or large cancels followed by same-side replenishment (R).
``metric`` selects direct count A, finite-window count K, amount M, amount
guidance multiple V, and M-family ratios/log-odds/imbalance.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase

from CalcFactor.Hawkess.runtime import HawkesEngine, HawkessConfig, run_factor, safe_ratio
from CalcFactor.Hawkess.hawkes import finite_horizon_integral


@dataclass(frozen=True)
class LargeEventConfig(HawkessConfig):
    family: str = "O"
    metric: str = "A"
    side: str = "D"

    def __post_init__(self):
        if self.family not in {"O", "T", "C", "R"}:
            raise ValueError("family must be O, T, C, or R")
        if self.metric not in {"A", "K", "M", "V", "M.R", "M.LOG", "M.N", "M.INF"}:
            raise ValueError("unknown large-event metric")
        if self.side not in {"B", "S", "D"}:
            raise ValueError("side must be B, S, or D")


class LargeEventPersistence(FactorBase):
    """One CalcFactor output; change config.family/metric for sibling variants."""

    def __init__(self, params, *, localdata, connection=None, l2_root=None):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        self.name = f"hawkess_{params.family.lower()}_{params.metric.lower().replace('.', '_')}"
        suffix = "" if params.metric in {"M.R", "M.LOG", "M.N"} else f".{params.side}"
        self.factor_id = f"{params.family}.{params.metric}{suffix}"
        self.model = {"O": "add_size", "T": "trade_size",
                      "C": "cancel_size", "R": "cancel_big_add"}[params.family]

    def calculate(self, asof, params, external=None):
        # 按大额委托、成交或撤单类型选择拟合模型。
        return self.engine.calculate(self, asof, params)

    def value(self, fit, stream, params):
        h = finite_horizon_integral(fit, params.finite_horizon_seconds)
        a = fit.excitation
        _t, k, amounts, _side, _duration = stream
        if params.family == "R":
            buy_source, sell_source = 0, 1
            buy_targets, sell_targets = [4], [5]
        else:
            buy_source, sell_source = 0, 1
            buy_targets, sell_targets = [0, 2], [1, 3]
        buy_count = sum(a[row, buy_source] for row in buy_targets)
        sell_count = sum(a[row, sell_source] for row in sell_targets)
        def combine(buy, sell):
            if params.side == "B": return buy
            if params.side == "S": return sell
            return buy-sell
        if params.metric == "A":
            return combine(buy_count,sell_count)
        if params.metric == "K":
            return combine(sum(h[row,buy_source] for row in buy_targets),
                           sum(h[row,sell_source] for row in sell_targets))
        target_buy = amounts[np.isin(k, buy_targets)]
        target_sell = amounts[np.isin(k, sell_targets)]
        source_buy = amounts[k == buy_source]
        source_sell = amounts[k == sell_source]
        if params.metric == "M.INF":
            buy_m = buy_count*float(target_buy.mean()) if len(target_buy) else np.nan
            sell_m = sell_count*float(target_sell.mean()) if len(target_sell) else np.nan
        else:
            buy_m = sum(h[row,buy_source] for row in buy_targets)*float(target_buy.mean()) if len(target_buy) else np.nan
            sell_m = sum(h[row,sell_source] for row in sell_targets)*float(target_sell.mean()) if len(target_sell) else np.nan
        if params.metric in {"M", "M.INF"}:
            return combine(buy_m,sell_m)
        if params.metric == "M.R":
            return safe_ratio(buy_m,sell_m)
        if params.metric == "M.LOG":
            return float(np.log(buy_m/sell_m)) if buy_m>0 and sell_m>0 else np.nan
        if params.metric == "M.N":
            return (buy_m-sell_m)/(buy_m+sell_m) if buy_m+sell_m>0 else np.nan
        if params.metric == "V":
            buy_v=safe_ratio(buy_m,float(source_buy.mean()) if len(source_buy) else np.nan)
            sell_v=safe_ratio(sell_m,float(source_sell.mean()) if len(source_sell) else np.nan)
            return combine(buy_v,sell_v)
        raise ValueError(params.metric)


# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,family="O",metric="A",side="D", gpus=None):
    return run_factor(LargeEventPersistence,root,start,end,save=save,l2_root=l2_root,
                      gpus=gpus, params=LargeEventConfig(family=family,metric=metric,side=side))

if __name__=="__main__":
    main(start="2024-01-01",end="2026-09-30",family="O",metric="A")
