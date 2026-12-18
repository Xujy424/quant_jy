"""Composite factor calculation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from CalcAlpha.baseline.data_utils import ROOT, DATA_ROOT, load_signal, standardize, save_factor


def calculate_equal(source=ROOT, data_root=DATA_ROOT, block_size=256, name='sjk_equal'):
    """Compute and save the equal-weight composite in date blocks."""
    dates, ticks, signal = load_signal(source)
    values = np.full((len(dates), len(ticks)), np.nan, dtype=np.float32)
    for start in range(0, len(dates), block_size):
        stop = min(start + block_size, len(dates))
        x = standardize(signal[start:stop])
        count = np.isfinite(x).sum(axis=1)
        np.divide(np.nansum(x, axis=1), count,
                  out=values[start:stop], where=count > 0)
        del x
        print(f'{name}: {stop}/{len(dates)}', flush=True)
    return save_factor(name, dates, ticks, values, data_root)


if __name__ == '__main__':
    calculate_equal()
