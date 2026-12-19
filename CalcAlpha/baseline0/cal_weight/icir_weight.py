"""Composite factor calculation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from CalcAlpha.baseline.data_utils import ROOT, DATA_ROOT, load_signal, standardize, save_factor, load_binary


def calculate_weight(source=ROOT, data_root=DATA_ROOT, window=252,
                     min_periods=60, lag=0, block_size=256, name='sjk_icir'):
    """Compute and save the signed rolling ICIR composite in date blocks."""
    dates, ticks, signal = load_signal(source)
    ic_path = Path(source) / 'factor_ic.bin'
    ic = load_binary(ic_path, signal.shape[:2])
    rolling = pd.DataFrame(np.where(np.isfinite(ic), ic, np.nan)).rolling(window, min_periods=min_periods)
    ir = (rolling.mean() / rolling.std().replace(0, np.nan)).shift(lag).to_numpy(dtype=np.float32)
    ir = np.where(np.isfinite(ir), ir, 0)
    values = np.full((len(dates), len(ticks)), np.nan, dtype=np.float32)
    for start in range(0, len(dates), block_size):
        stop = min(start + block_size, len(dates))
        x = standardize(signal[start:stop])
        denom = np.einsum('tfn,tf->tn', np.isfinite(x), np.abs(ir[start:stop]), optimize=True)
        np.nan_to_num(x, copy=False)
        x *= ir[start:stop, :, None]
        np.divide(x.sum(axis=1), denom,
                  out=values[start:stop], where=denom > 0)
        del x
        print(f'{name}: {stop}/{len(dates)}', flush=True)
    return save_factor(name, dates, ticks, values, data_root)


if __name__ == '__main__':
    calculate_weight()
