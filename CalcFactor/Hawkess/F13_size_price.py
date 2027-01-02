"""Size-split price transmission families F29/F30/F31 with side variants."""
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine,run_factor,safe_ratio

class SizePriceTransmission(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,metric="F29.L",side="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        if metric not in {"F29.L","F29.S","F30","F31.L","F31.S","F31.SIZE"} or side not in {"B","S","D"}:
            raise ValueError("invalid size-price metric/side")
        self.metric,self.side=metric,side; self.model="trade_size_price"
        self.factor_id=f"{metric}.{side}"; self.name=f"hawkess_{metric.lower().replace('.', '_')}_{side.lower()}"
    def calculate(self, asof, params, external=None):
        # 按成交金额区分大单和小单，计算价格传导。
        return self.engine.calculate(self, asof, params)

    def value(self,fit,stream,params):
        a=fit.excitation; _t,k,amount,_s,_d=stream
        nb=a[4,0]-a[5,0]; ns=a[5,1]-a[4,1]
        sb=a[4,2]-a[5,2]; ss=a[5,3]-a[4,3]
        if self.metric=="F29.L": buy,sell=nb,ns
        elif self.metric=="F29.S": buy,sell=sb,ss
        elif self.metric=="F30": buy,sell=nb-sb,ns-ss
        else:
            means=[float(amount[k==i].mean()) if (k==i).any() else np.nan for i in range(4)]
            if not all(np.isfinite(means)):return float("nan")
            ub,us,usb,uss=nb/means[0],ns/means[1],sb/means[2],ss/means[3]
            if self.metric=="F31.L": buy,sell=ub,us
            elif self.metric=="F31.S": buy,sell=usb,uss
            else: buy,sell=ub-usb,us-uss
        return buy if self.side=="B" else sell if self.side=="S" else buy-sell

# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,metric="F29.L",side="D", gpus=None):
    return run_factor(partial(SizePriceTransmission, metric=metric,side=side),
                      root,start,end,save=save,l2_root=l2_root,gpus=gpus, params=HawkessConfig())
if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",metric="F29.L",side="D")
