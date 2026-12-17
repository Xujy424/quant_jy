"""Backtest any saved composite factor using next-day VWAP returns."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Models.baseline.data_utils import ROOT, DATA_ROOT, load_binary


def run(names=('sjk_equal', 'sjk_icir'), source=ROOT, output='outputs/sjk',
        data_root=DATA_ROOT, start=None, end=None, normalization='factor',
        num_groups=10, neutralize=True, transform='asinh'):
    """Run long/short reports for composite fields already saved in factor_pool."""
    from SingleFactorTest.base.factorbase import FactorBase
    from SingleFactorTest.perform.overall_cross_section import basic_info, plot_basic_info, table_yearly_performance
    dates = pd.to_datetime(np.load(Path(source)/'factor_trade_dates.npy', allow_pickle=True))
    ticks = np.char.strip(np.load(Path(source)/'stock_tick.npy', allow_pickle=True).astype(str))
    return_path = Path(source) / 'vwap_ret.bin'
    returns = load_binary(return_path, (len(dates), len(ticks)))
    valid = ~pd.isna(dates)
    future = pd.DataFrame(returns[valid], index=dates[valid], columns=ticks).shift(-1).loc[:, ~np.isin(ticks, ['', '0', '000000', 'nan', 'None'])]
    future = future.where(np.isfinite(future))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    names = (names,) if isinstance(names, str) else names
    start = pd.Timestamp(start) if start is not None else future.index.min()
    end = pd.Timestamp(end) if end is not None else future.index.max()
    for name in names:
        base = FactorBase(name, normalization=normalization, root=data_root,
                          start=start, end=end, history_years=end.year - start.year + 1,
                          neutralize=neutralize, transform=transform, num_groups=num_groups)
        base.load()
        base.process_alpha()
        base.labels = {1: future.reindex(index=base.dates, columns=base.ticks)}
        info = basic_info(base, construction='longshort', normalization=normalization,
                          num_groups=num_groups, group_numbers=(num_groups, 1))
        fig = plot_basic_info(info, base.report_start)
        fig.savefig(output/f'{name}_plot_basic_info.png', dpi=160)
        info.to_csv(output/f'{name}_basic_info.csv')
        yearly = table_yearly_performance(info, base.report_start)
        yearly.to_csv(output/f'{name}_yearly.csv')
        results[name] = dict(base=base, info=info, figure=fig, yearly=yearly)
    return results


if __name__ == '__main__':
    run()
