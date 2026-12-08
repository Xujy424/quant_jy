"""Huber 四模型独立回测：T 日 alpha，T+1 VWAP 买入，T+2 VWAP 卖出。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk')
MODELS = ('base', 'concat', 'film', 'moe')


def load_dates(path):
    idx = pd.DatetimeIndex(pd.to_datetime(np.load(path, allow_pickle=True).astype(str)))
    if idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing:
        raise ValueError(f'日期轴无效: {path}')
    return idx


def load_ticks(path):
    raw = np.load(path, allow_pickle=True).astype(str)
    ids = np.flatnonzero(np.char.str_len(raw) == 6)
    ticks = pd.Index(raw[ids])
    if not len(ticks) or not ticks.is_unique:
        raise ValueError(f'有效股票轴无效: {path}')
    return raw, ids, ticks


def group_weights(alpha, groups=10, weight='rank'):
    ids = np.flatnonzero(np.isfinite(alpha))
    if len(ids) < groups:
        raise ValueError('有效股票不足，无法分组')
    ids = ids[np.argsort(alpha[ids], kind='stable')]
    w = np.zeros((groups, len(alpha)))
    for i, ix in enumerate(np.array_split(ids, groups)):
        if weight == 'equal':
            s = np.ones(len(ix))
        else:
            # 截面排名线性赋权：低半区更偏低分，高半区更偏高分；同分同权。
            s = pd.Series(alpha[ix]).rank(method='average').to_numpy()
            if i < groups / 2:
                s = len(ix) + 1 - s
        w[i, ix] = s / s.sum()
    return np.vstack((w, .5 * (w[-1] - w[0])))


def ic_metrics(a, y):
    valid = np.isfinite(a) & np.isfinite(y)
    x, r = a[valid], y[valid]
    if len(x) < 3 or np.std(x) == 0 or np.std(r) == 0:
        return np.nan, np.nan, len(x)
    return (np.corrcoef(x, r)[0, 1],
            np.corrcoef(pd.Series(x).rank(), pd.Series(r).rank())[0, 1], len(x))


def performance(r, turnover):
    x = r.to_numpy(float)
    if not np.isfinite(x).all() or (x <= -1).any():
        raise ValueError('组合净资产非正或收益非有限')
    nav = np.r_[1., np.cumprod(1 + x)]
    vol = x.std(ddof=1) if len(x) > 1 else np.nan
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    annual = nav[-1] ** (252 / len(x)) - 1
    return dict(annual_return=annual, annual_volatility=vol * np.sqrt(252),
                sharpe=x.mean() / vol * np.sqrt(252) if vol > 1e-12 else np.nan,
                max_drawdown=dd, calmar=annual / -dd if dd < 0 else np.nan,
                turnover_daily=turnover.mean(), cumulative_return=nav[-1]-1)


def run(root, models_dir, output, weight='rank', groups=10, start=None, end=None):
    root, models_dir, output = map(Path, (root, models_dir, output))
    if groups < 2:
        raise ValueError('groups 至少为 2')
    dates = load_dates(root/'factor_trade_dates.npy')
    raw_ticks, raw_ids, raw_codes = load_ticks(root/'stock_tick.npy')
    shape = (len(dates), len(raw_ticks))
    path = root/'vwap_ret.bin'
    if path.stat().st_size != np.prod(shape)*8:
        raise ValueError(f'{path}: 字节数与 float64 {shape} 不匹配')
    ret = np.memmap(path, dtype='<f8', mode='r', shape=shape)
    signals = {}
    common_dates, common_ticks = dates, raw_codes
    for model in MODELS:
        p = models_dir/f'{model}_run'/model
        ds = load_dates(p/'alpha_dates.npy')
        ts, ids, codes = load_ticks(p/'alpha_ticks.npy')
        a = np.load(p/'alpha.npy', mmap_mode='r')
        if a.shape != (len(ds), len(ts)):
            raise ValueError(f'{model}: alpha 轴长度不匹配')
        if not ds.isin(dates).all() or not codes.isin(raw_codes).all():
            raise ValueError(f'{model}: 预测日期或股票不在原始轴中')
        signals[model] = (a, ds, ids, codes)
        common_dates = common_dates.intersection(ds)
        common_ticks = common_ticks.intersection(codes)
    if start:
        common_dates = common_dates[common_dates >= pd.Timestamp(start)]
    if end:
        common_dates = common_dates[common_dates <= pd.Timestamp(end)]
    # 延用原脚本 ret[t+1] 口径，去除不能完成 T+2 平仓的末尾日期。
    days = dates.get_indexer(common_dates)
    keep = days + 2 < len(dates)
    common_dates, days = common_dates[keep], days[keep]
    if not len(days) or not len(common_ticks) or np.any(np.diff(days) != 1):
        raise ValueError('共同回测日期为空或不连续，或股票交集为空')
    cols = raw_ids[raw_codes.get_indexer(common_ticks)]
    alphas = {}
    for model, (a, ds, ids, codes) in signals.items():
        alphas[model] = np.asarray(a[np.ix_(ds.get_indexer(common_dates), ids[codes.get_indexer(common_ticks)])], dtype=float)
    # 公平比较：仅按当日四模型均有预测的股票确定共同股票池，不用未来收益筛选。
    mask = np.logical_and.reduce([np.isfinite(a) for a in alphas.values()])
    for a in alphas.values():
        a[~mask] = np.nan
    y = np.asarray(ret[np.ix_(days+1, cols)], dtype=float)
    invalid = ~np.isfinite(y)
    y[invalid] = np.nan
    r = np.where(invalid, 0., y)
    names = [f'G{i+1}' for i in range(groups)] + ['LongShort']
    idx = common_dates.rename('signal_date')
    output.mkdir(parents=True, exist_ok=True)
    ic_rows, perf_rows, navs = {}, [], {}
    print(f'{idx[0].date()} ~ {idx[-1].date()}, days={len(idx)}, common stocks={len(common_ticks)}, weight={weight}', flush=True)
    for model, alpha in alphas.items():
        daily, rets, turns, missing = [], [], [], []
        previous = None
        for a, label, rr, bad in zip(alpha, y, r, invalid):
            daily.append((*ic_metrics(a, label), np.isfinite(a).sum()))
            w = group_weights(a, groups, weight)
            pnl = w @ rr
            if (1 + pnl <= 0).any():
                raise ValueError(f'{model}: 组合净资产非正')
            turns.append(np.full(len(names), np.nan) if previous is None else .5*np.abs(w-previous).sum(axis=1))
            previous = w * (1 + rr)[None, :] / (1 + pnl)[:, None]
            rets.append(pnl)
            missing.append(np.abs(w) @ bad.astype(float))
        daily = pd.DataFrame(daily, index=idx, columns=['ic','rankic','n_label','n_signal'])
        returns, turnover, missing = [pd.DataFrame(x, index=idx, columns=names) for x in (rets, turns, missing)]
        nav = (1 + returns).cumprod()
        perf = pd.DataFrame({c: performance(returns[c], turnover[c]) for c in names}).T
        perf['missing_return_weight_mean'] = missing.mean()
        perf.index.name = 'portfolio'
        perf_rows.append(perf.assign(model=model).reset_index())
        ic_rows[model] = dict(mean_ic=daily.ic.mean(), mean_rankic=daily.rankic.mean(),
                              icir_daily=daily.ic.mean()/daily.ic.std() if daily.ic.std()>1e-12 else np.nan,
                              rankicir_daily=daily.rankic.mean()/daily.rankic.std() if daily.rankic.std()>1e-12 else np.nan,
                              evaluated_days=daily.rankic.notna().sum(), backtest_days=len(idx))
        p = output/model
        p.mkdir(exist_ok=True)
        for name, frame in [('daily_ic',daily),('daily_returns',returns),('daily_turnover',turnover),
                            ('missing_return_weight',missing),('nav',nav),('performance',perf)]:
            frame.to_csv(p/f'{name}.csv')
        nav = pd.concat([pd.DataFrame(1., index=[idx[0]-pd.Timedelta(days=1)], columns=names),nav])
        navs[model] = nav
        ax = nav[names[:-1]].plot(figsize=(12,6), linewidth=1.2, title=f'{model}: quantile NAV ({weight} weight)')
        ax.set_ylabel('NAV'); ax.grid(alpha=.2); ax.figure.tight_layout()
        ax.figure.savefig(p/'group_returns.png', dpi=160); plt.close(ax.figure)
        print(f'{model}: IC={ic_rows[model]["mean_ic"]:.5f} RankIC={ic_rows[model]["mean_rankic"]:.5f}', flush=True)
    ic = pd.DataFrame.from_dict(ic_rows, orient='index'); ic.index.name='model'
    perf = pd.concat(perf_rows, ignore_index=True)
    ic.to_csv(output/'ic_summary.csv'); perf.to_csv(output/'performance.csv',index=False)
    for col, filename in [('LongShort','longshort_comparison'),(f'G{groups}','longonly_comparison')]:
        curves = pd.DataFrame({m: navs[m][col]-1 for m in MODELS})
        curves.to_csv(output/f'{filename}.csv')
        ax = curves.plot(figsize=(12,6), linewidth=1.5, title=f'{col} cumulative return ({weight} weight)')
        ax.axhline(0, linewidth=.8); ax.set_ylabel('Cumulative return'); ax.grid(alpha=.2)
        ax.figure.tight_layout(); ax.figure.savefig(output/f'{filename}.png',dpi=160); plt.close(ax.figure)
    print('\nIC summary:\n'+ic.round(6).to_string())
    print('\nLong-short performance (decimal):\n'+perf[perf.portfolio=='LongShort'].round(6).to_string(index=False))
    if perf.missing_return_weight_mean.max()>0:
        print('WARNING: 缺失收益暂按0估值，检查 missing_return_weight.csv。')
    return ic, perf


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--models-dir', type=Path, default=Path('./outputs/v3_huber_711'))
    p.add_argument('--output', type=Path, default=Path('./outputs/v3_huber_backtest_rank'))
    p.add_argument('--weight', choices=['rank','equal'], default='rank')
    p.add_argument('--groups', type=int, default=10)
    p.add_argument('--start'); p.add_argument('--end')
    a = p.parse_args()
    run(a.root,a.models_dir,a.output,a.weight,a.groups,a.start,a.end)
