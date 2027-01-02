"""Grouped order-flow Hawkes variants F1-F4 and F2 subfamilies."""
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import sys
from time import perf_counter
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.runtime import HawkessConfig, HawkesEngine,run_factor,safe_ratio

class OrderIntensityFactor(FactorBase):
    def __init__(self,params,*,localdata,connection=None,l2_root=None,metric="F1",side="D",device=None):
        super().__init__(params, localdata=localdata, connection=connection)
        self.engine = HawkesEngine(localdata, l2_root=l2_root)
        self.device = device
        # F1-F4 only need order additions. One exchange-wide array load avoids
        # rescanning the same unsorted parquet row groups for each stock batch.
        if device is not None or "HAWKESS_BATCH_SIZE" not in os.environ:
            self.engine.reader.batch_size = self.axis.tick_count
        valid={"F1","F2.CROSS","F2.NET","F2.W","F2.SHARE","F2.CROSS_SUM","F3","F3.N","F4.T","F4.M"}
        if metric not in valid or side not in {"B","S","D"}: raise ValueError("invalid order-intensity metric/side")
        self.metric,self.side=metric,side
        self.factor_id=({"F2.CROSS": "F2.CB" if side=="B" else "F2.CS" if side=="S" else "F2d",
                         "F2.NET": f"F2a.{side}", "F2.W":"F2b.W",
                         "F2.SHARE":f"F2c.{side}", "F2.CROSS_SUM":"F2d",
                         "F3.N":"F3.N"}.get(metric,f"{metric}.{side}"))
        self.name=f"hawkess_{self.factor_id.lower().replace('.', '_')}"
    def value(self,fit,stream,params):
        a=fit.excitation; mu=fit.baseline
        if self.metric=="F1": buy,sell=a[0,0],a[1,1]
        elif self.metric=="F2.CROSS":
            buy,sell=a[1,0],a[0,1]
        elif self.metric=="F2.NET":
            buy,sell=a[0,0]-a[1,0],a[1,1]-a[0,1]
        elif self.metric=="F2.W":
            return (a[0,0]-a[1,0])*mu[0]-(a[1,1]-a[0,1])*mu[1]
        elif self.metric=="F2.SHARE":
            buy=safe_ratio(a[0,0],a[0,0]+a[1,0]); sell=safe_ratio(a[1,1],a[1,1]+a[0,1])
        elif self.metric=="F2.CROSS_SUM": return a[1,0]+a[0,1]
        elif self.metric=="F3": buy,sell=mu[0],mu[1]
        elif self.metric=="F3.N": return safe_ratio(mu[0]-mu[1],mu[0]+mu[1])
        elif self.metric=="F4.T": return fit.decay_time
        else:
            tau=fit.decay_time; buy,sell=a[0,0]*tau,a[1,1]*tau
        if self.metric == "F2.CROSS" and self.side == "D":
            return buy + sell
        return buy if self.side=="B" else sell if self.side=="S" else buy-sell
    def calculate(self,asof,params,external=None):
        if self.device is not None and self.metric not in {"F4.T", "F4.M"}:
            return self.calculate_gpu(asof, params)
        profile = self.engine.profile
        started = perf_counter() if profile else 0.0
        if profile:
            self.engine.reset_profile()
        out=np.full(self.axis.tick_count,np.nan,dtype=np.float32)
        workers = max(1, int(os.getenv("HAWKESS_WORKERS", "4")))
        if (workers > 1 and self.engine.reader.batch_size >= self.axis.tick_count
                and self.metric not in {"F4.T", "F4.M"}):
            load_started = perf_counter() if profile else 0.0
            for ticker in self.axis.ticks:
                self.engine.reader.read(asof, ticker, event_kinds=("add",))
            if profile:
                self.engine.timings["l2_read_and_batch_load"] += perf_counter() - load_started

            def fit_one(item):
                i, ticker = item
                fit, stream = self.engine.fit_for(asof, ticker, params, model="add")
                return i, self.value(fit, stream, params) if fit is not None else np.nan

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, value in pool.map(fit_one, enumerate(self.axis.ticks)):
                    out[i] = value
            if profile:
                elapsed = perf_counter() - started
                parts = " ".join(f"{key}={value:.2f}s" for key, value in self.engine.timings.items())
                counts = " ".join(f"{key}={value}" for key, value in self.engine.profile_counts.items())
                print(f"\\n[Hawkess profile {asof}] total={elapsed:.2f}s {parts} {counts}", flush=True)
            return out
        for i,ticker in enumerate(self.axis.ticks):
            if self.metric in {"F4.T","F4.M"}:
                b,_=self.engine.fit_for(asof,ticker,params,model="add_buy")
                s,_=self.engine.fit_for(asof,ticker,params,model="add_sell")
                if b is None or s is None: continue
                bv=b.decay_time if self.metric=="F4.T" else b.excitation[0,0]*b.decay_time
                sv=s.decay_time if self.metric=="F4.T" else s.excitation[0,0]*s.decay_time
                out[i]=bv if self.side=="B" else sv if self.side=="S" else bv-sv
                continue
            fit,stream=self.engine.fit_for(asof,ticker,params,model="add")
            if fit is None:continue
            out[i]=self.value(fit,stream,params)
        if profile:
            elapsed = perf_counter() - started
            parts = " ".join(f"{key}={value:.2f}s" for key, value in self.engine.timings.items())
            counts = " ".join(f"{key}={value}" for key, value in self.engine.profile_counts.items())
            print(f"\\n[Hawkess profile {asof}] total={elapsed:.2f}s {parts} {counts}", flush=True)
        return out

    def calculate_gpu(self, asof, params):
        from CalcFactor.Hawkess.events import event_stream
        from CalcFactor.Hawkess.gpu import fit_batch
        from CalcFactor.Hawkess.runtime import MODEL_TYPES

        # 先整理当天各股完整的委托事件，再分批交给当前 GPU。
        streams = []
        out = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        for i, ticker in enumerate(self.axis.ticks):
            raw = self.engine.reader.read(asof, ticker, event_kinds=("add",))
            stream = event_stream(raw, MODEL_TYPES["add"])
            if stream is not None and len(stream[0]) >= max(params.min_events, 4):
                streams.append((i, stream))
        for i, fit, stream in fit_batch(streams, params, self.device):
            if fit is not None:
                out[i] = self.value(fit, stream, params)
        return out


def main(root=None,start=None,end=None,*,save=True,l2_root=None,metric="F1",side="D",gpus=None):
    factory = partial(OrderIntensityFactor, metric=metric, side=side)
    return run_factor(factory,root,start,end,save=save,l2_root=l2_root,
                      params=HawkessConfig(),gpus=gpus)
if __name__=="__main__":
    main(start=os.getenv("HAWKESS_START", "2024-01-01"),
         end=os.getenv("HAWKESS_END", "2026-09-30"),
         metric="F1", side="D",
         gpus=tuple(map(int, os.getenv("HAWKESS_GPUS", "").split(",")))
         if os.getenv("HAWKESS_GPUS") else None)
