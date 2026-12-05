"""TSSUE: seasonal random walk with drift estimated from eight prior changes."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.profit import read_events, latest_events, quarterly_history, align, event_values
from CalcAlpha.base.run import run_history


@dataclass(frozen=True)
class TSSUEConfig:
    history_quarters: int = 8

    def __post_init__(self):
        if self.history_quarters < 2:
            raise ValueError("history_quarters must be at least 2")


def standardized_surprise(profit):
    """Require every historical quarter; sample std excludes the current change."""
    changes = profit[:, 4:] - profit[:, :-4]
    history = changes[:, :-1]
    scale = history.std(axis=1, ddof=1)
    out = np.full(len(profit), np.nan)
    valid = np.isfinite(changes).all(axis=1) & (scale > 0)
    out[valid] = (changes[valid, -1] - history[valid].mean(axis=1)) / scale[valid]
    return out


class TSSUEFactor(FactorBase):
    name = "tssue"

    def __init__(self, params, *, localdata):
        super().__init__(params, localdata=localdata)
        self._events = read_events(localdata)
        self._values = {}

    def calculate(self, asof, params, external=None):
        targets = latest_events(self._events, asof)
        if targets.is_empty():
            return np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        values = event_values(targets, self._values.setdefault(params, {}),
                              lambda pending: standardized_surprise(quarterly_history(
                                  self._events, pending, params.history_quarters + 5)))
        return align(self.axis, targets, values)


def main(root=None, start="2010-01-01", end="2026-09-30", *, save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT
    with DataPool(ROOT if root is None else root, asset="stock") as localdata:
        return run_history(TSSUEFactor(TSSUEConfig(), localdata=localdata),
                           start, end, save=save)


if __name__ == "__main__":
    main()
