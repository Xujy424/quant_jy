"""Date-at-a-time raw reader for CostTrace."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from GetData import DataPool


@dataclass
class CostTraceConfig:
    root: Path | None = None
    lookback: int = 40
    chip_bins: int = 96
    chip_limit: float = .7
    history_bins: int = 512
    history_limit: float = 3.5
    max_events: int = 4
    event_radius: int = 20
    event_bins: int = 64
    minute_slots: int = 241
    daily_volume_scale: float = .001


class CostTraceRawReader:
    """Keep raw fields mmap-backed and copy only the requested date."""
    fields = {
        "close": "d_essentials/close_adj",
        "volume": "d_essentials/volume",
        "turnover": "d_essentials/circ_turnover",
        "adjusting_factor": "d_essentials/adjusting_factor",
        "adjusting_const": "d_essentials/adjusting_const",
        "minute_price": "m_essentials/close",
        "minute_volume": "m_essentials/volume",
        "minute_amount": "m_essentials/amount",
    }

    def __init__(self, cfg):
        self.cfg = cfg
        self.pool = DataPool(cfg.root) if cfg.root is not None else DataPool()
        self.dates = self.pool.axis.trade_dates
        self.ticks = self.pool.axis.ticks
        self.arrays = {name: self.pool.load(path) for name, path in self.fields.items()}

    def read_day(self, day, device):
        n = len(self.ticks)
        raw = {}
        for name, array in self.arrays.items():
            row = np.asarray(array[day, ..., :n], dtype=np.float32)
            if name.startswith("minute_"):
                row = row[:self.cfg.minute_slots]
            host = torch.from_numpy(np.array(row, copy=True))
            raw[name] = host.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else host
        raw["date_idx"] = int(day)
        return raw

    def label(self, day, horizon):
        n = len(self.ticks)
        now = np.asarray(self.arrays["close"][day, :n], dtype=np.float64)
        future = np.asarray(self.arrays["close"][day+horizon, :n], dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ret = np.log(future / now)
        valid = np.isfinite(ret)
        result = np.full(n, np.nan, dtype=np.float32)
        if valid.sum() > 1:
            result[valid] = ((ret[valid]-ret[valid].mean()) /
                             max(float(ret[valid].std()), 1e-8)).astype(np.float32)
        return result

    def boundary(self, date, side="left"):
        return int(self.dates.searchsorted(np.datetime64(date), side=side))

    def close(self):
        self.pool.close()


__all__ = ["CostTraceConfig", "CostTraceRawReader"]
