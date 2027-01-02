"""F20 order-lifecycle rates built from Polars order-key joins.

One script covers cash/fill/cancel notionals and quantity fill/cancel rates,
with buy/sell/difference variants selected by arguments to ``main``.
"""
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine,run_factor,safe_ratio

class F20OrderLifecycle(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,metric="FILL",side="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        self.reader = self.engine.reader
        if metric not in {"G","OPP","REV","CASH","FILL","CXL","QF","QC"} or side not in {"B","S","D"}:
            raise ValueError("invalid F20 metric/side")
        self.metric,self.side=metric,side
        self.factor_id=f"F20.{metric}.{side}"
        self.name=f"hawkess_f20_{metric.lower()}_{side.lower()}"

    def calculate(self,asof,params,external=None):
        # 按指标选择订单关联统计或委托到成交的激发强度。
        out=np.full(self.axis.tick_count,np.nan,dtype=np.float32)
        if self.metric in {"G","OPP","REV"}:
            for i,ticker in enumerate(self.axis.ticks):
                fit,_=self.engine.fit_for(asof,ticker,params,model="order_trade")
                if fit is None: continue
                a=fit.excitation
                if self.metric=="G": buy,sell=a[2,0],a[3,1]
                elif self.metric=="OPP": buy,sell=a[3,0],a[2,1]
                else: buy,sell=a[0,3],a[1,2]
                value=buy if self.side=="B" else sell if self.side=="S" else buy-sell
                out[i]=value
            return out
        summary=self.reader.daily_order_summary(asof)
        if summary is None: return out
        field={"CASH":"fill_cash","FILL":"fill_at_init_price",
               "CXL":"cancel_at_init_price","QF":"fill_qty","QC":"cancel_qty"}[self.metric]
        denominator="initial_qty" if self.metric in {"QF","QC"} else "initial_amount"
        for i,ticker in enumerate(self.axis.ticks):
            sides=summary.get(int(str(ticker).zfill(6)))
            if not sides: continue
            def rate(sign):
                row=sides.get(sign)
                return safe_ratio(row[field],row[denominator]) if row else np.nan
            buy,sell=rate(1),rate(-1)
            if self.side=="B": value=buy
            elif self.side=="S": value=sell
            elif self.metric in {"CXL","QC"}: value=sell-buy
            else: value=buy-sell
            if np.isfinite(value): out[i]=value
        return out

# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,metric="FILL",side="D", gpus=None):
    return run_factor(partial(F20OrderLifecycle, metric=metric,side=side),
                      root,start,end,save=save,l2_root=l2_root,gpus=gpus, params=HawkessConfig())

if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",metric="FILL",side="D")
