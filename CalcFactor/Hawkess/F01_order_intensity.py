"""Grouped order-flow Hawkes variants F1-F4 and F2 subfamilies."""
import os
from functools import partial
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine,run_factor,safe_ratio

class OrderIntensityFactor(FactorBase):
    model = "add"

    def __init__(self,params,*,localdata,connection=None,l2_root=None,metric="F1",side="D",device=None):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        self.engine.device = device
        # 委托表按交易所读取，减少重复扫描。
        if device is not None or "HAWKESS_BATCH_SIZE" not in os.environ:
            self.engine.reader.batch_size = self.axis.tick_count

        # 生成报告编号和保存名称。
        metrics = {"F1", "F2.CROSS", "F2.NET", "F2.W", "F2.SHARE",
                   "F2.CROSS_SUM", "F3", "F3.N", "F4.T", "F4.M"}
        if metric not in metrics or side not in {"B", "S", "D"}:
            raise ValueError("无效的 F01 因子或买卖方向")
        self.metric, self.side = metric, side
        self.factor_id=({"F2.CROSS": "F2.CB" if side=="B" else "F2.CS" if side=="S" else "F2d",
                         "F2.NET": f"F2a.{side}", "F2.W":"F2b.W",
                         "F2.SHARE":f"F2c.{side}", "F2.CROSS_SUM":"F2d",
                         "F3.N":"F3.N"}.get(metric,f"{metric}.{side}"))
        self.name = f"hawkess_{self.factor_id.lower().replace('.', '_')}"

    def value(self, fit, stream, params):
        # 从拟合参数提取对应的买卖强度。
        a = fit.excitation
        mu = fit.baseline
        if self.metric=="F1": buy,sell=a[0,0],a[1,1]
        elif self.metric=="F2.CROSS":
            buy,sell=a[1,0],a[0,1]
        elif self.metric=="F2.NET":
            buy,sell=a[0,0]-a[1,0],a[1,1]-a[0,1]
        elif self.metric=="F2.W":
            return (a[0,0]-a[1,0])*mu[0]-(a[1,1]-a[0,1])*mu[1]
        elif self.metric=="F2.SHARE":
            buy = safe_ratio(a[0, 0], a[0, 0] + a[1, 0])
            sell = safe_ratio(a[1, 1], a[1, 1] + a[0, 1])
        elif self.metric=="F2.CROSS_SUM": return a[1,0]+a[0,1]
        elif self.metric=="F3": buy,sell=mu[0],mu[1]
        elif self.metric=="F3.N": return safe_ratio(mu[0]-mu[1],mu[0]+mu[1])
        if self.metric == "F2.CROSS" and self.side == "D":
            return buy + sell
        return {"B": buy, "S": sell, "D": buy - sell}[self.side]

    def calculate(self, asof, params, external=None):
        # F4 分别拟合买卖侧，再计算衰减时间或持续性。
        if self.metric in {"F4.T", "F4.M"}:
            values = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
            for i, ticker in enumerate(self.axis.ticks):
                buy, _ = self.engine.fit_for(asof, ticker, params, model="add_buy")
                sell, _ = self.engine.fit_for(asof, ticker, params, model="add_sell")
                if buy is None or sell is None:
                    continue
                buy_value, sell_value = buy.decay_time, sell.decay_time
                if self.metric == "F4.M":
                    buy_value *= buy.excitation[0, 0]
                    sell_value *= sell.excitation[0, 0]
                values[i] = {"B": buy_value, "S": sell_value, "D": buy_value - sell_value}[self.side]
            return values

        # F1 ? F3 ????????????
        return self.engine.calculate(self, asof, params)


# 统一入口，按交易日计算并按配置保存。
def main(root=None,start=None,end=None,*,save=True,l2_root=None,metric="F1",side="D",gpus=None):
    factory = partial(OrderIntensityFactor, metric=metric, side=side)
    return run_factor(factory,root,start,end,save=save,l2_root=l2_root,
                      params=HawkessConfig(),gpus=gpus)
if __name__=="__main__":
    # 在这里指定 GPU，例如 (0,) 用一张卡，(0, 2, 4, 6) 用四张卡，None 用 CPU。
    gpus = None
    main(start=os.getenv("HAWKESS_START", "2024-01-01"),
         end=os.getenv("HAWKESS_END", "2026-09-30"),
         metric="F1", side="D", gpus=gpus)
