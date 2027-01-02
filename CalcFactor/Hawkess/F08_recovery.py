"""Grouped F21 cancel/add recovery and withdrawal-response variants."""
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine,run_factor
from CalcFactor.Hawkess.hawkes import finite_horizon_integral

class F21Recovery(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,metric="REC",side="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        if metric not in {"REC","RET","K","M","TD"} or side not in {"B","S","D"}:
            raise ValueError("invalid F21 metric/side")
        self.metric,self.side=metric,side
        code={"REC":f"F21.{side}","RET":f"F21.RET.{side}",
              "K":"F21.KD","M":"F21.MD","TD":"F21.TD"}[metric]
        self.factor_id=code; self.name=code.lower().replace(".","_").replace("-","_")

    def calculate(self, asof, params, external=None):
        # 拟合撤单与新增委托，计算恢复和撤退响应。
        out = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        for i, ticker in enumerate(self.axis.ticks):
            if self.metric == "TD":
                buy, _ = self.engine.fit_for(asof, ticker, params, model="cancel_add_buy")
                sell, _ = self.engine.fit_for(asof, ticker, params, model="cancel_add_sell")
                if buy is not None and sell is not None:
                    out[i] = buy.decay_time - sell.decay_time
                continue
            fit, stream = self.engine.fit_for(asof, ticker, params, model="cancel_add")
            if fit is not None:
                out[i] = self.value(fit, stream, params)
        return out

    def value(self,fit,stream,params):
        a=fit.excitation; _t,k,amount,_s,_duration=stream
        if self.metric == "RET":
            buy_edge, sell_edge = (0, 2), (1, 3)
        else:
            buy_edge, sell_edge = (2, 0), (3, 1)
        if self.metric in {"REC", "RET"}:
            buy, sell = a[buy_edge], a[sell_edge]
        else:
            h=finite_horizon_integral(fit,params.finite_horizon_seconds)
            buy,sell=h[buy_edge],h[sell_edge]
        if self.metric == "M":
            target_buy = amount[k == 2]
            target_sell = amount[k == 3]
            buy=h[buy_edge]*float(target_buy.mean()) if len(target_buy) else np.nan
            sell=h[sell_edge]*float(target_sell.mean()) if len(target_sell) else np.nan
        if self.metric=="RET" and self.side=="D": return sell-buy
        return buy if self.side=="B" else sell if self.side=="S" else buy-sell

# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,metric="REC",side="D", gpus=None):
    return run_factor(partial(F21Recovery, metric=metric,side=side),root,start,end,
                      save=save,l2_root=l2_root,gpus=gpus, params=HawkessConfig())
if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",metric="REC",side="D")
