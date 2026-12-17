"""SJK composite factors, aligned to the shared database axes."""
from pathlib import Path
import os
import sys
from time import perf_counter
import numpy as np
import pandas as pd

if not __package__:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

if __name__ == '__main__':
    print('Loading GetData / AxisLoader...', flush=True)
from GetData.data_pool import AxisLoader
if __name__ == '__main__':
    print('Imports complete', flush=True)


DATA_ROOT = Path(os.environ.get('RESEARCH_DATA_ROOT', 'Z:/' if os.name == 'nt' else '/data/shanghai/xujiayi/workflow/data'))
ROOT = DATA_ROOT / 'stock/model_input/sjk'


def _load(source):
    source = Path(source)
    started = perf_counter()
    print(f'Reading dates: {source}', flush=True)
    dates = pd.to_datetime(np.load(source / 'factor_trade_dates.npy', allow_pickle=True))
    print(f'Dates loaded: {perf_counter() - started:.2f}s; reading ticks', flush=True)
    ticks = np.char.strip(np.load(source / 'stock_tick.npy', allow_pickle=True).astype(str))
    print('Ticks loaded; reading factor names', flush=True)
    names = np.load(source / 'factor_name.npy', allow_pickle=True)
    print('Mapping signal.bin (data read begins in the block loop)', flush=True)
    signal = np.memmap(source / 'signal.bin', dtype='float32', mode='r', shape=(len(dates), len(names), len(ticks)))
    print(f'Signal mapped: {signal.shape}; metadata {perf_counter() - started:.2f}s', flush=True)
    return dates, ticks, signal


def _standardize(x):
    started = perf_counter()
    print(f'Reading signal block: {x.nbytes / 1e6:.1f} MB', flush=True)
    x = np.array(x, dtype=np.float32)
    print(f'Block read: {perf_counter() - started:.2f}s; standardizing', flush=True)
    started = perf_counter()
    x[~np.isfinite(x)] = np.nan
    count = np.isfinite(x).sum(axis=-1, keepdims=True)
    mean = np.nansum(x, axis=-1, keepdims=True) / np.maximum(count, 1)
    x -= mean
    scale = np.sqrt(np.nansum(np.square(x), axis=-1, keepdims=True) / np.maximum(count, 1))
    np.divide(x, scale, out=x, where=scale > 1e-12)
    x = np.where(scale > 1e-12, x, np.nan)
    print(f'Standardization: {perf_counter() - started:.2f}s', flush=True)
    return x


def _save(name, dates, ticks, values, data_root):
    """Map source dates/stocks onto the full axis; leave uncovered cells NaN."""
    print(f'{name}: loading axis for saving', flush=True)
    axis = AxisLoader(data_root, 'stock')
    date_index = pd.DatetimeIndex(axis.trade_dates).get_indexer(pd.DatetimeIndex(dates))
    tick_index = pd.Index(axis.ticks.astype(str)).get_indexer(np.asarray(ticks, dtype=str))
    valid_dates, valid_ticks = date_index >= 0, tick_index >= 0

    path = Path(data_root) / 'stock/factor_pool' / f'{name}.bin'
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.memmap(path, dtype='float32', mode='w+',
                       shape=(len(axis.full_dates), len(axis.full_ticks)))
    print(f'{name}: initializing output {path}', flush=True)
    matrix[:] = np.nan
    matrix[np.ix_(date_index[valid_dates], tick_index[valid_ticks])] = np.asarray(values, dtype=np.float32)[np.ix_(valid_dates, valid_ticks)]
    print(f'{name}: flushing output to disk', flush=True)
    matrix.flush()
    del matrix
    print(f'{name}: saved', flush=True)
    return path


def calculate_equal(source=ROOT, data_root=DATA_ROOT, block_size=256):
    """Compute and save the equal-weight composite in date blocks."""
    dates, ticks, signal = _load(source)
    values = np.full((len(dates), len(ticks)), np.nan, dtype=np.float32)
    for start in range(0, len(dates), block_size):
        stop = min(start + block_size, len(dates))
        print(f'Processing dates {start}:{stop}', flush=True)
        x = _standardize(signal[start:stop])
        count = np.isfinite(x).sum(axis=1)
        np.divide(np.nansum(x, axis=1), count,
                  out=values[start:stop], where=count > 0)
        del x
        print(f'sjk_equal: {stop}/{len(dates)}', flush=True)
    return _save('sjk_equal', dates, ticks, values, data_root)


def calculate_weight(source=ROOT, data_root=DATA_ROOT, window=252,
                     min_periods=60, lag=0, block_size=256):
    """Compute and save the signed rolling ICIR composite in date blocks."""
    dates, ticks, signal = _load(source)
    print('Reading factor IC and calculating rolling ICIR...', flush=True)
    started = perf_counter()
    ic_path = Path(source) / 'factor_ic.bin'
    ic_dtype = np.dtype(f'f{ic_path.stat().st_size // (signal.shape[0] * signal.shape[1])}')
    ic = np.memmap(ic_path, dtype=ic_dtype, mode='r', shape=signal.shape[:2])
    rolling = pd.DataFrame(np.where(np.isfinite(ic), ic, np.nan)).rolling(window, min_periods=min_periods)
    ir = (rolling.mean() / rolling.std().replace(0, np.nan)).shift(lag).to_numpy(dtype=np.float32)
    ir = np.where(np.isfinite(ir), ir, 0)
    print(f'ICIR ready: {perf_counter() - started:.2f}s', flush=True)
    values = np.full((len(dates), len(ticks)), np.nan, dtype=np.float32)
    for start in range(0, len(dates), block_size):
        stop = min(start + block_size, len(dates))
        print(f'Processing dates {start}:{stop}', flush=True)
        x = _standardize(signal[start:stop])
        denom = np.einsum('tfn,tf->tn', np.isfinite(x), np.abs(ir[start:stop]), optimize=True)
        np.nan_to_num(x, copy=False)
        x *= ir[start:stop, :, None]
        np.divide(x.sum(axis=1), denom,
                  out=values[start:stop], where=denom > 0)
        del x
        print(f'sjk_icir: {stop}/{len(dates)}', flush=True)
    return _save('sjk_icir', dates, ticks, values, data_root)


def run_singlefactor(source=ROOT, output='outputs/sjk', data_root=DATA_ROOT):
    """Run long/short reports for composite fields already saved in factor_pool."""
    from SingleFactorTest.base.factorbase import FactorBase
    from SingleFactorTest.perform.overall_cross_section import basic_info, plot_basic_info, table_yearly_performance
    dates = pd.to_datetime(np.load(Path(source)/'factor_trade_dates.npy', allow_pickle=True))
    ticks = np.char.strip(np.load(Path(source)/'stock_tick.npy', allow_pickle=True).astype(str))
    return_path = Path(source) / 'vwap_ret.bin'
    return_dtype = np.dtype(f'f{return_path.stat().st_size // (len(dates) * len(ticks))}')
    returns = np.memmap(return_path, dtype=return_dtype, mode='r', shape=(len(dates), len(ticks)))
    valid = ~pd.isna(dates)
    future = pd.DataFrame(returns[valid], index=dates[valid], columns=ticks).shift(-1).loc[:, ~np.isin(ticks, ['', '0', '000000', 'nan', 'None'])]
    future = future.where(np.isfinite(future))
    if future.index.has_duplicates or future.columns.has_duplicates:
        raise ValueError('Return axes contain duplicates')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in ('sjk_equal', 'sjk_icir'):
        base = FactorBase(name, normalization='factor', root=data_root,
                          start=dates.min(), end=dates.max(),
                          history_years=dates.max().year - dates.min().year + 1)
        print(f'{name}: loading backtest fields', flush=True)
        base.load()
        print(f'{name}: preprocessing alpha', flush=True)
        base.process_alpha()
        base.labels = {1: future.reindex(index=base.dates, columns=base.ticks)}
        print(f'{name}: alpha coverage={np.isfinite(base.alpha.to_numpy()).mean():.2%}; '
              f'return coverage={np.isfinite(base.labels[1].to_numpy()).mean():.2%}', flush=True)
        info = basic_info(base, construction='longshort', normalization='factor')
        print(f'{name}: valid longshort returns={info.excess_return.notna().sum()}/{len(info)}', flush=True)
        fig = plot_basic_info(info, base.report_start)
        fig.savefig(output/f'{name}_plot_basic_info.png', dpi=160)
        info.to_csv(output/f'{name}_basic_info.csv')
        yearly = table_yearly_performance(info, base.report_start)
        yearly.to_csv(output/f'{name}_yearly.csv')
        results[name] = dict(base=base, info=info, figure=fig, yearly=yearly)
    return results



if __name__ == '__main__':
    print('Starting sjk_equal', flush=True)

    calculate_equal()
    calculate_weight()
    run_singlefactor()
