"""CalcFactor adapter shared by the Hawkess factor-family scripts."""
from dataclasses import dataclass

import numpy as np

from CalcFactor.base.core import FactorBase
from CalcFactor.Hawkess.events import L2DayReader, event_stream
from CalcFactor.Hawkess.hawkes import fit_hawkes, finite_horizon_integral


@dataclass(frozen=True)
class HawkessConfig:
    event_window: str = "add"  # add, trade, cancel, or add_trade_cancel
    big_order_quantile: float = .90
    min_events: int = 12
    beta_grid: tuple = (.02, .05, .1, .2)
    finite_horizon_seconds: float = 300.0

    def __post_init__(self):
        if self.event_window not in {"add", "trade", "cancel", "add_trade_cancel"}:
            raise ValueError("unknown event_window")
        if not 0 < self.big_order_quantile < 1:
            raise ValueError("big_order_quantile must be in (0, 1)")
        if self.min_events < 2 or self.finite_horizon_seconds <= 0:
            raise ValueError("min_events and finite_horizon_seconds must be positive")


class HawkessFactor(FactorBase):
    """Base implementation for one independently saved factor script.

    Concrete subclasses set ``factor_id`` and override ``value``. Fits are
    memoized by date, ticker and event specification within this instance.
    """
    factor_id = "hawkess_factor"

    def __init__(self, params, *, localdata, connection=None, l2_root=None):
        super().__init__(params, localdata=localdata, connection=connection)
        self.reader = L2DayReader(localdata, root=l2_root)
        self._cache_key = None
        self._cache = {}

    def fit_for(self, day, ticker, params, model="add"):
        key = (self.axis.date_position(day), int(ticker), model, params)
        if key in self._cache:
            return self._cache[key]
        raw = self.reader.read(day, ticker)
        if model == "add":
            types = (("add", 1), ("add", -1))
            stream = event_stream(raw, types)
        elif model == "trade":
            types = (("trade", 1), ("trade", -1))
            stream = event_stream(raw, types)
        elif model == "cancel":
            types = (("cancel", 1), ("cancel", -1))
            stream = event_stream(raw, types)
        elif model == "add_trade_cancel":
            types = (("add", 1), ("add", -1), ("cancel", 1),
                     ("cancel", -1), ("trade", 1), ("trade", -1))
            stream = event_stream(raw, types)
        else:
            raise ValueError(f"unknown Hawkes model: {model}")
        fit = None
        if stream is not None:
            t, k, _amount, _side, duration = stream
            fit = fit_hawkes(t, k, len(types), duration=duration,
                             beta_grid=params.beta_grid, min_events=params.min_events)
        self._cache[key] = (fit, stream)
        # A single daily cross-section can span many tickers; cap retained arrays.
        if len(self._cache) > max(2048, self.axis.tick_count * 2):
            self._cache.clear()
        return fit, stream

    def value(self, fit, stream, params):
        raise NotImplementedError

    def calculate(self, asof, params, external=None):
        values = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        model = getattr(self, "model", "add")
        for pos, ticker in enumerate(self.axis.ticks):
            fit, stream = self.fit_for(asof, ticker, params, model=model)
            if fit is None:
                continue
            value = self.value(fit, stream, params)
            if np.isfinite(value):
                values[pos] = value
        return values


def safe_ratio(a, b, eps=1e-12):
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and abs(b) > eps else np.nan

