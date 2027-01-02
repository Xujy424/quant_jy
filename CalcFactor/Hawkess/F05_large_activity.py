"""F17.NETL: large-event net notional activity; variants share one Polars path."""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine,run_factor

class F17LargeActivity(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,side="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        self.reader = self.engine.reader
        if side not in {"B","S","D"}: raise ValueError("side must be B/S/D")
        self.side=side; self.factor_id=f"F17.NETL.{side}"; self.name=f"hawkess_f17_netl_{side.lower()}"
    def calculate(self,asof,params,external=None):
        # 汇总大额新增、撤单和成交金额，计算净活动压力。
        out=np.full(self.axis.tick_count,np.nan,dtype=np.float32)
        large=self.reader.daily_large_summary(asof,params.big_order_quantile)
        if large is None:return out
        for i,ticker in enumerate(self.axis.ticks):
            e=large.get(int(str(ticker).zfill(6)))
            if e is None:continue
            net_buy=e.get((0,1),0.)-e.get((1,1),0.)-e.get((2,-1),0.)
            net_sell=e.get((0,-1),0.)-e.get((1,-1),0.)-e.get((2,1),0.)
            out[i]=net_buy if self.side=="B" else net_sell if self.side=="S" else net_buy-net_sell
        return out

# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,side="D"):
    return run_factor(lambda p,**kw:F17LargeActivity(p,**kw,side=side),root,start,end,
                      save=save,l2_root=l2_root,params=HawkessConfig())
if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",side="D")
