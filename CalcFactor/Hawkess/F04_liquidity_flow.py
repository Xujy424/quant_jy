"""Grouped daily liquidity/flow families F7 and F14-F19, including variants."""
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkesEngine, HawkessConfig, run_factor, safe_ratio

class LiquidityFlowFactor(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,metric="F7",side="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        allowed={"F7","F7.M","F14.BASE","F15.BASE","F16.BASE","F14.DYN","F15.DYN","F16.DYN",
                 "F16.RAW","F16.RAW.BASE","F17.R","F17.RAW","F17.NET","F18.ORIG","F19.ORIG","F18.CORR",
                 "F19.CORR","F19.D","F18.M","F19.M","F19.M.D"}
        if metric not in allowed or side not in {"B","S","D"}: raise ValueError("invalid liquidity flow metric/side")
        self.metric,self.side=metric,side
        single={"F14.BASE","F15.BASE","F16.BASE","F14.DYN","F15.DYN","F16.RAW.BASE","F18.ORIG","F19.ORIG","F18.CORR","F19.CORR","F18.M","F19.M","F19.M.D"}
        self.factor_id=metric if metric in single else f"{metric}.{side}"
        self.name=f"hawkess_{self.factor_id.lower().replace('.', '_')}_{side.lower()}"
    def summary_value(self,e,ticker,params):
        get=lambda event,side,field:e.get((event,side),(0,0.))[field]
        addb,adds=get(0,1,0),get(0,-1,0); cxlb,cxls=get(2,1,0),get(2,-1,0)
        addbm,addsm=get(0,1,1),get(0,-1,1); cxlbm,cxlsm=get(2,1,1),get(2,-1,1)
        tradeb,trades=get(1,1,0),get(1,-1,0)
        tradebm,tradesm=get(1,1,1),get(1,-1,1)
        if self.metric=="F7": b,s=safe_ratio(addb,cxlb),safe_ratio(adds,cxls)
        elif self.metric=="F7.M": b,s=safe_ratio(addbm,cxlbm),safe_ratio(addsm,cxlsm)
        elif self.metric in {"F14.DYN","F15.DYN","F16.DYN"}:
            b,s=safe_ratio(cxlb,addb),safe_ratio(cxls,adds)
        elif self.metric=="F16.RAW":
            b,s=cxlb/14220.0,cxls/14220.0
        elif self.metric=="F17.R": b,s=safe_ratio(cxlbm,addbm),safe_ratio(cxlsm,addsm)
        elif self.metric=="F17.RAW": b,s=cxlbm/14220.0,cxlsm/14220.0
        elif self.metric=="F17.NET":
            b=addbm-cxlbm-tradesm; s=addsm-cxlsm-tradebm
        elif self.metric=="F18.ORIG": b,s=safe_ratio(tradesm,addsm),np.nan
        elif self.metric=="F19.ORIG": b,s=np.nan,safe_ratio(tradebm,addbm)
        elif self.metric=="F18.CORR": b,s=safe_ratio(trades,addb),np.nan
        elif self.metric=="F19.CORR": b,s=np.nan,safe_ratio(tradeb,adds)
        elif self.metric=="F19.D":
            b,s=safe_ratio(trades,addb),safe_ratio(tradeb,adds)
        elif self.metric=="F18.M": b,s=safe_ratio(tradesm,addbm),np.nan
        elif self.metric=="F19.M": b,s=np.nan,safe_ratio(tradebm,addsm)
        elif self.metric=="F19.M.D": b,s=safe_ratio(tradesm,addbm),safe_ratio(tradebm,addsm)
        else: b,s=safe_ratio(trades,addb),safe_ratio(tradeb,adds)
        if self.metric in {"F18.ORIG","F18.CORR","F18.M","F14.DYN"}: return b
        if self.metric in {"F19.ORIG","F19.CORR","F19.M","F15.DYN"}: return s
        if self.metric in {"F19.D","F19.M.D","F16.DYN"}: return s-b
        if self.side=="B": return b
        if self.side=="S": return s
        return b-s
    def calculate(self,asof,params,external=None):
        # 按指标选择事件统计或 Hawkes 基础强度。
        if self.metric not in {"F14.BASE","F15.BASE","F16.BASE","F16.RAW.BASE"}:
            return self.engine.calculate_summary(self, asof, params)
        out=np.full(self.axis.tick_count,np.nan,dtype=np.float32)
        for i,ticker in enumerate(self.axis.ticks):
            fit,_=self.engine.fit_for(asof,ticker,params,model="add_trade_cancel")
            if fit is None:continue
            b=safe_ratio(fit.baseline[2],fit.baseline[0])
            s=safe_ratio(fit.baseline[3],fit.baseline[1])
            if self.metric=="F16.RAW.BASE": out[i]=fit.baseline[3]-fit.baseline[2]
            else: out[i]=b if self.metric=="F14.BASE" else s if self.metric=="F15.BASE" else s-b
        return out

# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,metric="F7",side="D", gpus=None):
    return run_factor(partial(LiquidityFlowFactor, metric=metric,side=side),root,start,end,
                      save=save,l2_root=l2_root,gpus=gpus, params=HawkessConfig())
if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",metric="F7",side="D")
