"""原始 signal 等权基线：T 日信号，T+1 VWAP 买入，T+2 VWAP 卖出。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk')


def mmap(path, dtype, shape):
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if path.stat().st_size != expected:
        raise ValueError(f'{path}: 文件字节数与 {shape}, {dtype} 不匹配')
    return np.memmap(path, dtype=dtype, mode='r', shape=shape)


def equal_signal(raw, zscore=False):
    """[F,N] -> [N]，缺失因子不计入分母；全缺失股票保留 NaN。"""
    valid = np.isfinite(raw)
    x = np.where(valid, raw, 0).astype(np.float64)
    if zscore:
        count = valid.sum(axis=1, keepdims=True).clip(min=1)
        x -= x.sum(axis=1, keepdims=True) / count
        x[~valid] = 0
        sd = np.sqrt((x*x).sum(axis=1, keepdims=True) / count)
        x /= np.maximum(sd, 1e-6)
        np.clip(x, -5, 5, out=x)
    count = valid.sum(axis=0)
    return np.divide(x.sum(axis=0), count, out=np.full(raw.shape[1], np.nan), where=count>0)


def ic_metrics(alpha, y):
    valid = np.isfinite(alpha) & np.isfinite(y)
    x, r = alpha[valid], y[valid]
    if len(x) < 3 or np.std(x)==0 or np.std(r)==0:
        return np.nan, np.nan, len(x)
    ic = np.corrcoef(x, r)[0, 1]
    rankic = np.corrcoef(pd.Series(x).rank().to_numpy(), pd.Series(r).rank().to_numpy())[0, 1]
    return ic, rankic, len(x)


def group_weights(alpha, groups):
    """仅按 T 日因子排序，G1 最低、G10 最高；组内股票等权。"""
    ids = np.flatnonzero(np.isfinite(alpha))
    if len(ids) < groups:
        raise ValueError(f'有效股票仅 {len(ids)} 只，无法划分 {groups} 组')
    ids = ids[np.argsort(alpha[ids], kind='stable')]
    w = np.zeros((groups, len(alpha)))
    for i, ix in enumerate(np.array_split(ids, groups)):
        w[i, ix] = 1.0 / len(ix)
    return w


def drift_weights(w, r, pnl):
    """按实际持有期收益漂移至下次调仓前；分母为各组合净资产。"""
    if np.any(1+pnl <= 0):
        raise ValueError('组合净资产非正，无法继续计算复利及换手')
    return w * (1+r)[None, :] / (1+pnl)[:, None]


def performance(returns, turnover, annual=252):
    r = returns.to_numpy(dtype=float)
    if np.any(~np.isfinite(r)) or np.any(r <= -1):
        raise ValueError(f'{returns.name}: 组合收益非有限或净资产非正')
    nav = np.r_[1., np.cumprod(1+r)]
    vol = r.std(ddof=1) if len(r)>1 else np.nan
    return dict(annual_return=nav[-1]**(annual/len(r))-1,
                annual_volatility=vol*np.sqrt(annual),
                sharpe=r.mean()/vol*np.sqrt(annual) if vol>1e-12 else np.nan,
                max_drawdown=np.min(nav/np.maximum.accumulate(nav)-1),
                turnover_daily=turnover.mean(), cumulative_return=nav[-1]-1)


def run(root, output, start=None, end=None, groups=10, zscore=False, exclude=()):
    root, output = Path(root), Path(output)
    if groups < 2:
        raise ValueError('groups 至少为 2')
    dates = pd.DatetimeIndex(pd.to_datetime(np.load(root/'factor_trade_dates.npy', allow_pickle=True).astype(str)))
    ticks = np.load(root/'stock_tick.npy', allow_pickle=True).astype(str)
    names = np.load(root/'factor_name.npy', allow_pickle=True).astype(str)
    if ticks.ndim!=1 or names.ndim!=1 or dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError('日期、股票或因子轴不合法')
    ids = np.flatnonzero(np.char.str_len(ticks)==6)
    if not len(ids) or len(set(ticks[ids]))!=len(ids) or len(set(names))!=len(names):
        raise ValueError('有效股票为空或股票/因子名称重复')
    unknown = set(exclude)-set(names)
    if unknown:
        raise ValueError(f'待排除因子不存在: {unknown}')
    fac = np.flatnonzero(~np.isin(names, exclude))
    if not len(fac):
        raise ValueError('没有剩余因子')
    t, f, n = len(dates), len(names), len(ticks)
    signal = mmap(root/'signal.bin', '<f4', (t,f,n))
    ret = mmap(root/'vwap_ret.bin', '<f8', (t,n))
    days = np.arange(max(0,t-2))  # 最后两日无完整未来标签，不进入回测
    if start: days = days[dates[days]>=pd.Timestamp(start)]
    if end: days = days[dates[days]<=pd.Timestamp(end)]
    if not len(days): raise ValueError('回测期间没有有效日期')
    output.mkdir(parents=True, exist_ok=True)
    columns = [f'G{i+1}' for i in range(groups)] + ['LongShort']
    daily, rets, turns, missing = [], [], [], []
    previous = None
    print(f'factor count={len(fac)}, stocks={len(ids)}, dates={dates[days[0]].date()} ~ {dates[days[-1]].date()}, zscore={zscore}, exclude={list(exclude)}', flush=True)
    for k, day in enumerate(days, 1):
        # 每日顺序读原始截面，不加载整个 signal，不展开历史窗口。
        a = equal_signal(signal[day][np.ix_(fac, ids)], zscore)
        y = np.asarray(ret[day+1, ids], dtype=np.float64).copy()
        y[~np.isfinite(y)] = np.nan
        ic, ric, count = ic_metrics(a, y)
        daily.append((ic, ric, count, np.isfinite(a).sum()))
        g = group_weights(a, groups)
        # 多空总敞口=1：高分组 +50%，低分组 -50%。
        w = np.vstack((g, .5*(g[-1]-g[0])))
        # 不能按未来收益可用性选股。缺失收益暂按零估值，并单独披露敞口。
        invalid = ~np.isfinite(y)
        r = np.where(invalid, 0., y)
        pnl = w @ r
        missing.append(np.abs(w) @ invalid.astype(float))
        # 首日建仓不计入平均换手；之后按漂移后权重计算单边换手。
        turns.append(np.full(len(columns), np.nan) if previous is None else .5*np.abs(w-previous).sum(axis=1))
        previous = drift_weights(w, r, pnl)
        rets.append(pnl)
        if k==1 or k%100==0 or k==len(days):
            print(f'backtest: {k}/{len(days)}', flush=True)
    idx = dates[days].rename('signal_date')
    daily = pd.DataFrame(daily, index=idx, columns=['ic','rankic','n_label','n_signal'])
    returns = pd.DataFrame(rets, index=idx, columns=columns)
    turnover = pd.DataFrame(turns, index=idx, columns=columns)
    missing = pd.DataFrame(missing, index=idx, columns=columns)
    nav = (1+returns).cumprod()
    summary = pd.DataFrame({c: performance(returns[c], turnover[c]) for c in columns}).T
    summary.index.name = 'portfolio'
    summary['missing_return_weight_mean'] = missing.mean()
    ic_summary = pd.Series({'mean_ic':daily.ic.mean(), 'mean_rankic':daily.rankic.mean(),
                            'icir_daily':daily.ic.mean()/daily.ic.std() if daily.ic.std()>1e-12 else np.nan,
                            'rankicir_daily':daily.rankic.mean()/daily.rankic.std() if daily.rankic.std()>1e-12 else np.nan,
                            'evaluated_days':daily.rankic.notna().sum(), 'backtest_days':len(days), 'factor_count':len(fac)}, name='value')
    for name, frame in [('daily_ic',daily), ('daily_returns',returns), ('daily_turnover',turnover),
                        ('missing_return_weight',missing), ('nav',nav), ('performance',summary), ('ic_summary',ic_summary)]:
        frame.to_csv(output/f'{name}.csv')
    # 起始净值 1，按实际交易日净值绘图。
    base = pd.DataFrame(1., index=pd.DatetimeIndex([dates[days[0]]-pd.Timedelta(days=1)]), columns=columns)
    plot_nav = pd.concat([base,nav])
    fig, ax = plt.subplots(figsize=(12,6))
    plot_nav.iloc[:,:groups].plot(ax=ax, linewidth=1.3)
    ax.set(title='Equal-weight signal: quantile portfolios (G1 low, G10 high)' if groups==10 else 'Equal-weight signal: quantile portfolios (low to high)', ylabel='NAV', xlabel='Signal date')
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(output/'group_returns.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12,5))
    (plot_nav['LongShort']-1).plot(ax=ax, linewidth=1.5)
    ax.axhline(0, linewidth=.8); ax.set(title='Long-short cumulative return (gross exposure = 1)', ylabel='Cumulative return', xlabel='Signal date')
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(output/'longshort_returns.png', dpi=160); plt.close(fig)
    print('\nIC summary:\n'+ic_summary.to_string(), flush=True)
    print('\nPortfolio performance (decimal):\n'+summary.round(6).to_string(), flush=True)
    print(f'\nSaved to {output.resolve()}', flush=True)
    if missing.to_numpy().max()>0:
        print('WARNING: 持仓中存在缺失未来收益，暂按零估值；请检查 missing_return_weight.csv 后再解释绩效。', flush=True)
    return daily, returns, turnover, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=Path('./outputs/signal_equal_weight'))
    p.add_argument('--start'); p.add_argument('--end')
    p.add_argument('--groups', type=int, default=10)
    p.add_argument('--zscore', action='store_true', help='先逐日逐因子截面 Z-score 并截尾至 ±5')
    p.add_argument('--exclude', nargs='*', default=[], help='指定不参与等权的因子名称')
    a = p.parse_args()
    run(a.root,a.output,a.start,a.end,a.groups,a.zscore,a.exclude)


if __name__=='__main__':
    main()
