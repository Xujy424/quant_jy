"""Reusable array loading, cross-sectional normalization and axis-aligned saving.

Importing this module does not read source data.
"""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd

if not __package__:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from GetData.data_pool import AxisLoader, DataPool


DATA_ROOT = Path(os.environ.get('RESEARCH_DATA_ROOT', 'Z:/' if os.name == 'nt' else '/data/shanghai/xujiayi/workflow/data'))
ROOT = DATA_ROOT / 'stock/model_input/sjk'


def load_stock_valid(dates, ticks, data_root=DATA_ROOT):
    """Align daily tradable_t == 1 to the signal date/stock axes."""
    with DataPool(data_root, asset='stock') as data:
        tradable = data.get_field('basic/tradable_t')
        return tradable.reindex(index=pd.DatetimeIndex(dates),
                                columns=np.asarray(ticks, dtype=str)).eq(1).to_numpy()


def load_binary(path, shape):
    """Map a float32/float64 binary array using its shape and file size."""
    path = Path(path)
    count = int(np.prod(shape))
    size = path.stat().st_size
    if count <= 0 or size not in (count * 4, count * 8):
        raise ValueError(f'{path}: 文件大小 {size} 与形状 {shape} 不匹配')
    dtype = np.dtype(f'f{size // count}')
    return np.memmap(path, dtype=dtype, mode='r', shape=shape)


def load_signal(source=ROOT):
    source = Path(source)
    dates = pd.to_datetime(np.load(source / 'factor_trade_dates.npy', allow_pickle=True))
    ticks = np.char.strip(np.load(source / 'stock_tick.npy', allow_pickle=True).astype(str))
    names = np.load(source / 'factor_name.npy', allow_pickle=True)
    signal = load_binary(source / 'signal.bin', (len(dates), len(names), len(ticks)))
    return dates, ticks, signal


def standardize(x):
    x = np.array(x, dtype=np.float32)
    x[~np.isfinite(x)] = np.nan
    count = np.isfinite(x).sum(axis=-1, keepdims=True)
    mean = np.nansum(x, axis=-1, keepdims=True) / np.maximum(count, 1)
    x -= mean
    scale = np.sqrt(np.nansum(np.square(x), axis=-1, keepdims=True) / np.maximum(count, 1))
    np.divide(x, scale, out=x, where=scale > 1e-12)
    x = np.where(scale > 1e-12, x, np.nan)
    return x


def save_factor(name, dates, ticks, values, data_root=DATA_ROOT, asset='stock', folder='factor_pool'):
    """Map source dates/stocks onto the full axis; leave uncovered cells NaN."""
    axis = AxisLoader(data_root, asset)
    date_index = pd.DatetimeIndex(axis.trade_dates).get_indexer(pd.DatetimeIndex(dates))
    tick_index = pd.Index(axis.ticks.astype(str)).get_indexer(np.asarray(ticks, dtype=str))
    valid_dates, valid_ticks = date_index >= 0, tick_index >= 0

    path = Path(data_root) / asset / folder / f'{name}.bin'
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.memmap(path, dtype='float32', mode='w+',
                       shape=(len(axis.full_dates), len(axis.full_ticks)))
    matrix[:] = np.nan
    matrix[np.ix_(date_index[valid_dates], tick_index[valid_ticks])] = np.asarray(values, dtype=np.float32)[np.ix_(valid_dates, valid_ticks)]
    matrix.flush()
    del matrix
    return path
