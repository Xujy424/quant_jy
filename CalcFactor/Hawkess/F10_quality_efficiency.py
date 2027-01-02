"""Grouped F8/F9 transmission, absorption, F25 efficiency and FQ composite variants."""
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine,run_factor,safe_ratio
from CalcFactor.Hawkess.hawkes import conditional_source_contributions

class QualityAndEfficiency(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,metric="F25",side="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        if metric not in {"F8.ST","F8.DYN","F9.DYN","F9.M","F9.ATTR","F25","FQ"} or side not in {"B","S","D"}: raise ValueError("invalid metric/side")
        self.metric,self.side=metric,side; self.model="trade_price"
        self.factor_id=f"{metric}.{side}"; self.name=f"hawkess_{metric.lower().replace('.', '_')}_{side.lower()}"
    def calculate(self, asof, params, external=None):
        # 用成交和价格变动事件拟合传导模型。
        return self.engine.calculate(self, asof, params)

    def value(self,fit,stream,params):
        a=fit.excitation; _t,k,amount,_s,_d=stream
        bamt,samt=amount[k==0],amount[k==1]
        buy_net=a[2,0]-a[3,0]; sell_net=a[3,1]-a[2,1]
        buy_unit=safe_ratio(buy_net,float(bamt.mean())) if len(bamt) else np.nan
        sell_unit=safe_ratio(sell_net,float(samt.mean())) if len(samt) else np.nan
        if self.metric=="F8.ST":
            buy=safe_ratio(a[2,0],a[0,0]); sell=safe_ratio(a[3,1],a[1,1])
        elif self.metric=="F8.DYN":
            grid,contrib=conditional_source_contributions(fit,_t,k,_d,step=60.0)
            if contrib is None:return float("nan")
            # Normalize target price excitation attributed to one trade side by
            # that source-side conditional intensity, then compare directions.
            buy_intensity=fit.baseline[0]+contrib[:,0,:].sum(axis=1)
            sell_intensity=fit.baseline[1]+contrib[:,1,:].sum(axis=1)
            buy=safe_ratio(float(contrib[:,2,0].mean()),float(buy_intensity.mean()))
            sell=safe_ratio(float(contrib[:,3,1].mean()),float(sell_intensity.mean()))
        elif self.metric in {"F9.DYN","F9.M","F9.ATTR"}:
            buy_count,sell_count=np.count_nonzero(k==0),np.count_nonzero(k==1)
            up_count,down_count=np.count_nonzero(k==2),np.count_nonzero(k==3)
            if self.metric=="F9.DYN":
                buy=safe_ratio(buy_count,up_count); sell=safe_ratio(sell_count,down_count)
            elif self.metric=="F9.M":
                buy=safe_ratio(float(bamt.sum()),up_count) if len(bamt) else np.nan
                sell=safe_ratio(float(samt.sum()),down_count) if len(samt) else np.nan
            else:
                buy=safe_ratio(float(bamt.sum()),a[2,0]) if len(bamt) else np.nan
                sell=safe_ratio(float(samt.sum()),a[3,1]) if len(samt) else np.nan
        elif self.metric=="F25":
            buy,sell=buy_unit,sell_unit
        elif self.metric=="FQ":
            if not len(bamt) or not len(samt): return float("nan")
            buy_dir=safe_ratio(a[2,0],a[2,0]+a[3,0])
            sell_dir=safe_ratio(a[3,1],a[3,1]+a[2,1])
            buy=a[0,0]*fit.decay_time*buy_dir*buy_unit
            sell=a[1,1]*fit.decay_time*sell_dir*sell_unit
        return buy if self.side=="B" else sell if self.side=="S" else buy-sell

# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,metric="F25",side="D", gpus=None):
    return run_factor(partial(QualityAndEfficiency, metric=metric,side=side),root,start,end,
                      save=save,l2_root=l2_root,gpus=gpus, params=HawkessConfig())
if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",metric="FQ",side="D")
