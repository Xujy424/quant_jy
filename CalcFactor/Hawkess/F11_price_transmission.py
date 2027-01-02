"""Grouped trade-to-price transmission and price-self-excitation families."""
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine,run_factor,safe_ratio
from CalcFactor.Hawkess.hawkes import finite_horizon_integral

class PriceTransmission(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,metric="F23",side="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        if metric not in {"F10.NET","F10.H","F23","F23.REV","F24","F27.A","F27.T","F27.M","F28"} or side not in {"B","S","D"}:
            raise ValueError("invalid price-transmission metric/side")
        self.metric,self.side=metric,side
        code=({"F23.REV":f"F23.REV{side}","F10.NET":f"F10.NET{side}",
               "F10.H":"F10.H"}.get(metric,f"{metric}.{side}"))
        self.factor_id=code; self.name=f"hawkess_{code.lower().replace('.', '_')}"
        self.model="trade_price"
    def value(self,fit,stream,params):
        a=fit.excitation
        if self.metric=="F10.NET": buy,sell=a[2,0]-a[3,0],a[3,1]-a[2,1]
        elif self.metric=="F10.H":
            h=finite_horizon_integral(fit,params.finite_horizon_seconds)
            buy,sell=h[2,0]-h[3,0],h[3,1]-h[2,1]
        elif self.metric=="F23": buy,sell=a[2,0],a[3,1]
        elif self.metric=="F23.REV": buy,sell=a[3,0],a[2,1]
        elif self.metric=="F24":
            buy=safe_ratio(a[2,0],a[2,0]+a[3,0]); sell=safe_ratio(a[3,1],a[3,1]+a[2,1])
        elif self.metric=="F28": buy,sell=a[2,0]*fit.decay_time,a[3,1]*fit.decay_time
        else: raise ValueError("F27 uses the separate up/down univariate fits")
        if self.metric=="F10.H" and self.side!="D":
            return buy if self.side=="B" else sell
        return buy if self.side=="B" else sell if self.side=="S" else buy-sell
    def calculate(self,asof,params,external=None):
        # 按指标选择联合传导拟合或价格事件单变量拟合。
        if self.metric not in {"F27.A","F27.T","F27.M"}:
            return self.engine.calculate(self, asof, params)
        out=np.full(self.axis.tick_count,np.nan,dtype=np.float32)
        for i,ticker in enumerate(self.axis.ticks):
            up,_=self.engine.fit_for(asof,ticker,params,model="price_up")
            down,_=self.engine.fit_for(asof,ticker,params,model="price_down")
            if up is None or down is None:continue
            if self.metric=="F27.A": b,s=up.excitation[0,0],down.excitation[0,0]
            elif self.metric=="F27.T": b,s=up.decay_time,down.decay_time
            else: b,s=up.excitation[0,0]*up.decay_time,down.excitation[0,0]*down.decay_time
            out[i]=b if self.side=="B" else s if self.side=="S" else b-s
        return out

# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,metric="F23",side="D", gpus=None):
    return run_factor(partial(PriceTransmission, metric=metric,side=side),root,start,end,
                      save=save,l2_root=l2_root,gpus=gpus, params=HawkessConfig())
if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",metric="F23",side="D")
