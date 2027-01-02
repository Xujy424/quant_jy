"""F17.STOCK: quantity inventory change on initially large passive order IDs."""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine,run_factor

class F17LargePassiveInventory(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,side="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        self.reader = self.engine.reader
        if side not in {"B","S","D"}: raise ValueError("side must be B/S/D")
        self.side=side; self.factor_id=f"F17.STOCK.{side}"; self.name=f"hawkess_f17_stock_{side.lower()}"
    def calculate(self,asof,params,external=None):
        # 按原始大单编号关联成交和撤单，计算剩余库存。
        out=np.full(self.axis.tick_count,np.nan,dtype=np.float32)
        stock=self.reader.daily_large_stock(asof,params.big_order_quantile)
        if stock is None:return out
        for i,ticker in enumerate(self.axis.ticks):
            e=stock.get(int(str(ticker).zfill(6)))
            if e is None:continue
            buy,sell=e.get(1,0.),e.get(-1,0.)
            out[i]=buy if self.side=="B" else sell if self.side=="S" else buy-sell
        return out

# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,side="D"):
    return run_factor(lambda p,**kw:F17LargePassiveInventory(p,**kw,side=side),root,start,end,
                      save=save,l2_root=l2_root,params=HawkessConfig())
if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",side="D")
