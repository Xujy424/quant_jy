"""Finite-horizon log-price-magnitude response, J.B/J.S/J.D variants."""
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine,run_factor
from CalcFactor.Hawkess.hawkes import finite_horizon_integral

class PriceMagnitudeResponse(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,side="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        self.side=side; self.factor_id=f"J.{side}"; self.name=f"hawkess_j_{side.lower()}"
        self.model="trade_price"
    def calculate(self, asof, params, external=None):
        # 用有限时间窗内的激发和价格跳幅计算响应。
        return self.engine.calculate(self, asof, params)

    def value(self,fit,stream,params):
        h=finite_horizon_integral(fit,params.finite_horizon_seconds)
        _t,k,marks,_s,_d=stream
        up=marks[k==2]; down=marks[k==3]
        if not len(up) or not len(down): return float("nan")
        up_jump,down_jump=float(up.mean()),float(down.mean())
        buy=h[2,0]*up_jump-h[3,0]*down_jump
        sell=h[3,1]*down_jump-h[2,1]*up_jump
        return buy if self.side=="B" else sell if self.side=="S" else buy-sell

# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,side="D", gpus=None):
    return run_factor(partial(PriceMagnitudeResponse, side=side),root,start,end,
                      save=save,l2_root=l2_root,gpus=gpus, params=HawkessConfig())
if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",side="D")
