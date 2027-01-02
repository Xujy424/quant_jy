"""Shared Hawkess configuration, fit cache and history-runner helpers.

Factor implementations inherit CalcFactor.base.core.FactorBase directly and
compose a HawkesEngine for Level-2 loading and cached model fits.
"""
from dataclasses import dataclass
from collections import defaultdict
import os
from pathlib import Path
import sys
from time import perf_counter
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from CalcFactor.Hawkess.events import L2DayReader, event_stream
from CalcFactor.Hawkess.hawkes import fit_hawkes, fit_hawkes_batch_gpu


MODEL_TYPES = {
    "add": (("add", 1), ("add", -1)),
    "add_buy": (("add", 1),),
    "add_sell": (("add", -1),),
    "price_up": (("price_up", 0),),
    "price_down": (("price_down", 0),),
    "add_trade_cancel": (("add", 1), ("add", -1), ("cancel", 1),
                         ("cancel", -1), ("trade", 1), ("trade", -1)),
    "trade_price": (("trade", 1), ("trade", -1), ("price_up", 0), ("price_down", 0)),
    "cancel_add": (("cancel", 1), ("cancel", -1), ("add", 1), ("add", -1)),
    "cancel_add_buy": (("cancel", 1), ("add", 1)),
    "cancel_add_sell": (("cancel", -1), ("add", -1)),
    "order_trade": (("add", 1), ("add", -1), ("trade", 1), ("trade", -1)),
}
SIZE_MODELS = {"add_size": ("add", 0), "trade_size": ("trade", 1),
               "cancel_size": ("cancel", 2), "trade_size_price": ("trade", 1),
               "cancel_big_add": ("cancel", 2)}


@dataclass(frozen=True)
class HawkessConfig:
    big_order_quantile: float = .90
    min_events: int = 12
    beta_grid: tuple = (.02, .05, .1, .2)
    finite_horizon_seconds: float = 300.0
    snapshot_interval: str = "1m"
    snapshot_topn: int = 10

class HawkesEngine:
    """Compose L2 event preparation and cached Hawkes fits into a factor."""
    def __init__(self, localdata, *, l2_root=None):
        batch_setting = os.getenv("HAWKESS_BATCH_SIZE", "2048")
        batch_size = (localdata.axis.tick_count if batch_setting.lower() == "all"
                      else int(batch_setting))
        self.reader = L2DayReader(localdata, root=l2_root, batch_size=batch_size)
        self.axis = self.reader.axis
        self.device = None
        self._cache = {}
        self.profile = os.getenv("HAWKESS_PROFILE") == "1"
        self.timings = defaultdict(float)
        self.profile_counts = defaultdict(int)

    def reset_profile(self):
        self.timings.clear()
        self.profile_counts.clear()

    def calculate_gpu(self, factor, day, params, *, model, device):
        # 整理当前交易日各股事件，保留股票轴的位置。
        self.reader.batch_size = self.axis.tick_count
        types = MODEL_TYPES[model]
        event_kinds = tuple(dict.fromkeys(kind for kind, _ in types))
        streams = []
        values = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        for i, ticker in enumerate(self.axis.ticks):
            raw = self.reader.read(day, ticker, event_kinds=event_kinds)
            stream = event_stream(raw, types)
            if stream is not None and len(stream[0]) >= max(params.min_events, 4):
                streams.append((i, stream))

        # 批量拟合后调用因子自己的公式，恢复股票轴顺序。
        for i, fit, stream in fit_hawkes_batch_gpu(streams, params, device):
            if fit is not None:
                values[i] = factor.value(fit, stream, params)
        return values

    def calculate(self, factor, asof, params):
        if self.device is not None and factor.model == "add":
            return self.calculate_gpu(factor, asof, params, model=factor.model, device=self.device)
        values = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        for i, ticker in enumerate(self.axis.ticks):
            fit, stream = self.fit_for(asof, ticker, params, model=factor.model)
            if fit is not None:
                values[i] = factor.value(fit, stream, params)
        return values

    def calculate_summary(self, factor, asof, params):
        values = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        summary = self.reader.daily_summary(asof)
        if summary is None:
            return values
        for i, ticker in enumerate(self.axis.ticks):
            events = summary.get(int(str(ticker).zfill(6)))
            if events is not None:
                values[i] = factor.summary_value(events, ticker, params)
        return values

    def fit_for(self, day, ticker, params, model="add"):
        key = (self.axis.date_position(day), int(ticker), model, params)
        if key in self._cache:
            if self.profile:
                self.profile_counts["fit_cache_hit"] += 1
            return self._cache[key]
        if model in MODEL_TYPES:
            event_kinds = tuple({kind for kind, _side, *_rest in MODEL_TYPES[model]
                                 if kind in {"add", "trade", "cancel"}})
        else:
            kind, _code = SIZE_MODELS[model]
            event_kinds = (kind, "add") if model == "cancel_big_add" else (kind,)
        started = perf_counter() if self.profile else 0.0
        uses_price = model in {"trade_price", "trade_size_price", "price_up", "price_down"}
        raw = self.reader.read(day, ticker, event_kinds=event_kinds,
                               snapshot_interval=params.snapshot_interval if uses_price else None,
                               snapshot_topn=params.snapshot_topn)
        if self.profile:
            self.timings["l2_read_and_batch_load"] += perf_counter() - started
            self.profile_counts["ticker_requests"] += 1
        if raw is None:
            return None, None
        if model in MODEL_TYPES:
            types = MODEL_TYPES[model]
        elif model in SIZE_MODELS:
            kind, code = SIZE_MODELS[model]
            amount = raw["price"] * raw["qty"]
            selected = raw["event"] == code
            if not selected.any():
                self._cache[key] = (None, None)
                return None, None
            threshold = np.quantile(amount[selected], params.big_order_quantile)
            types = ((kind, 1, threshold), (kind, -1, threshold),
                     (kind, 1, (0.0, threshold)), (kind, -1, (0.0, threshold)))
            if model == "cancel_big_add":
                types += (("add", 1), ("add", -1))
            elif model == "trade_size_price":
                types += (("price_up", 0), ("price_down", 0))
        else:
            raise ValueError(f"unknown Hawkes model: {model}")
        started = perf_counter() if self.profile else 0.0
        stream = event_stream(raw, types)
        if self.profile:
            self.timings["event_stream"] += perf_counter() - started
        fit = None
        if stream is not None:
            t, k, _amount, _side, duration = stream
            started = perf_counter() if self.profile else 0.0
            fit = fit_hawkes(t, k, len(types), duration=duration,
                             beta_grid=params.beta_grid, min_events=params.min_events,
                             assume_sorted=True)
            if self.profile:
                self.timings["hawkes_fit"] += perf_counter() - started
                self.profile_counts["streams_fitted"] += 1
        self._cache[key] = (fit, stream)
        # A single daily cross-section can span many tickers; cap retained arrays.
        if len(self._cache) > max(2048, self.axis.tick_count * 2):
            self._cache.clear()
        return fit, stream


def safe_ratio(a, b, eps=1e-12):
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and abs(b) > eps else np.nan


def _gpu_window(factory, root, dates, l2_root, params, gpu):
    from GetData import DataPool

    # 每个进程在指定 GPU 上逐日计算，返回按交易日排列的结果。
    with DataPool(root, asset="stock") as localdata:
        factor = factory(params, localdata=localdata, l2_root=l2_root)
        factor.engine.device = f"cuda:{gpu}"
        return np.stack([factor(day) for day in dates])


def run_factor(factor_class, root=None, start=None, end=None, *, save=True, l2_root=None,
               params=None, gpus=None):
    from GetData import DataPool
    from UpdateData.config import ROOT
    from CalcFactor.base.run import run_history
    from CalcFactor.base.core import factor_matrix
    root = ROOT if root is None else root
    params = params or HawkessConfig()
    with DataPool(root, asset="stock") as localdata:
        dates = localdata.axis.trade_dates
        factor = factor_class(params, localdata=localdata, l2_root=l2_root)
        start = dates[0] if start is None else np.datetime64(start, "D")
        end = dates[-1] if end is None else np.datetime64(end, "D")
        if not gpus:
            return run_history(factor, start, end, save=save)

        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        # 按交易日数量均分连续窗口，每张卡只接收一个窗口。
        left, right = dates.searchsorted(start), dates.searchsorted(end, side="right")
        selected = dates[left:right]
        devices = tuple(dict.fromkeys(gpus))[:len(selected)]
        if not devices:
            return run_history(factor, start, end, save=save)
        windows = np.array_split(selected, len(devices))
        with ProcessPoolExecutor(len(devices), mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(_gpu_window, factor_class, root, days, l2_root, params, gpu)
                    for gpu, days in zip(devices, windows)]
            result = np.concatenate([job.result() for job in jobs])

        # 所有窗口完成后，由主进程统一更新因子文件。
        if save:
            path = Path(root) / "stock" / "factor_pool" / f"{factor.name}.bin"
            with factor_matrix(path, localdata.axis) as matrix:
                matrix[left:right, :localdata.axis.tick_count] = result
            return selected, None, path
        return selected, result, None

