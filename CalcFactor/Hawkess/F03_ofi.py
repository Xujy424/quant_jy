"""OFI: regular-grid real-time fitted order-flow intensity imbalance."""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkesEngine,HawkessConfig,run_factor
from CalcFactor.Hawkess.hawkes import conditional_intensity_samples

class OrderFlowImbalance(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,variant="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        self.variant=variant
        self.factor_id=f"OFI.{variant}"
        self.name=f"hawkess_ofi_{variant.lower()}"
    def calculate(self,asof,params,external=None):
        out=np.full(self.axis.tick_count,np.nan,dtype=np.float32)
        for i,ticker in enumerate(self.axis.ticks):
            fit,stream=self.engine.fit_for(asof,ticker,params,model="add")
            if fit is None: continue
            _t,k,_a,_s,duration=stream
            grid,lam=conditional_intensity_samples(fit,_t,k,duration,step=60.0)
            if lam is None or not len(grid): continue
            delta=lam[:,0]-lam[:,1]
            out[i]=delta.mean() if self.variant=="D" else np.mean(delta/np.maximum(lam.sum(axis=1),1e-12))
        return out

def main(root=None,start=None,end=None,*,save=True,l2_root=None,variant="D"):
    return run_factor(lambda p,**kw:OrderFlowImbalance(p,**kw,variant=variant),root,start,end,
                      save=save,l2_root=l2_root,params=HawkessConfig())
if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",variant="D")
