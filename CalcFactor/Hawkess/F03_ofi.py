"""OFI: regular-grid real-time fitted order-flow intensity imbalance."""
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkesEngine,HawkessConfig,run_factor
from CalcFactor.Hawkess.hawkes import conditional_intensity_samples

class OrderFlowImbalance(FactorBase):
    model = "add"

    def __init__(self,params,*,localdata,connection=None,l2_root=None,variant="D"):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        self.variant=variant
        self.factor_id=f"OFI.{variant}"
        self.name=f"hawkess_ofi_{variant.lower()}"
    def calculate(self,asof,params,external=None):
        # 拟合买卖新增委托，供分钟强度差计算使用。
        return self.engine.calculate(self, asof, params)

    def value(self, fit, stream, params):
        # 用拟合参数计算分钟强度，再取日内平均买卖差。
        times, kinds, _, _, duration = stream
        grid, intensity = conditional_intensity_samples(fit, times, kinds, duration, step=60.0)
        if intensity is None or not len(grid):
            return np.nan
        delta = intensity[:, 0] - intensity[:, 1]
        if self.variant == "D":
            return delta.mean()
        return np.mean(delta / np.maximum(intensity.sum(axis=1), 1e-12))

# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,variant="D", gpus=None):
    return run_factor(partial(OrderFlowImbalance, variant=variant),root,start,end,
                      save=save,l2_root=l2_root,gpus=gpus, params=HawkessConfig())
if __name__=="__main__": main(start="2024-01-01",end="2026-09-30",variant="D")
