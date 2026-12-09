"""四个 Huber 模型 + 原始因子等权：统一 1/5 日 IC，五日交错持仓回测。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk')
MODELS = ('base', 'concat', 'film', 'moe')


def dates_of(p):
    d = pd.DatetimeIndex(pd.to_datetime(np.load(p, allow_pickle=True).astype(str)))
    if d.hasnans or not d.is_unique or not d.is_monotonic_increasing:
        raise ValueError(f'日期轴异常: {p}')
    return d


def ticks_of(p):
    a = np.load(p, allow_pickle=True).astype(str)
    ids = np.flatnonzero(np.char.str_len(a) == 6)
    codes = pd.Index(a[ids])
    if not len(ids) or not codes.is_unique:
        raise ValueError(f'股票轴异常: {p}')
    return a, ids, codes


def mmap(p, dtype, shape):
    if p.stat().st_size != np.prod(shape)*np.dtype(dtype).itemsize:
        raise ValueError(f'文件大小与形状不符: {p}')
    return np.memmap(p, dtype=dtype, mode='r', shape=shape)


def equal_signal(x, zscore=False):
    valid = np.isfinite(x)
    x = np.where(valid, x, 0.).astype(np.float64)
    if zscore:
        count = valid.sum(axis=1, keepdims=True).clip(min=1)
        x -= x.sum(axis=1, keepdims=True)/count
        x[~valid] = 0.
        x /= np.maximum(np.sqrt((x*x).sum(axis=1, keepdims=True)/count), 1e-6)
        np.clip(x, -5, 5, out=x)
    n = valid.sum(axis=0)
    return np.divide(x.sum(axis=0), n, out=np.full(x.shape[1], np.nan), where=n>0)


def ic(a, y, valid):
    x, r = a[valid], y[valid]
    if len(x)<3 or np.std(x)==0 or np.std(r)==0:
        return np.nan, np.nan
    return np.corrcoef(x,r)[0,1], np.corrcoef(pd.Series(x).rank(),pd.Series(r).rank())[0,1]


def weights(a, groups):
    ids = np.flatnonzero(np.isfinite(a))
    if len(ids)<groups: raise ValueError('共同有效股票不足')
    ids = ids[np.argsort(a[ids], kind='stable')]
    w = np.zeros((groups+1,len(a)))
    for i, ix in enumerate(np.array_split(ids,groups)):
        w[i,ix] = 1/len(ix)
    w[-1] = .5*(w[-2]-w[0])
    return w


def performance(r, turn):
    x = r.to_numpy(float)
    nav = np.r_[1.,np.cumprod(1+x)]
    if not np.isfinite(nav).all() or (nav<=0).any(): raise ValueError('净值非正或非有限')
    vol = x.std(ddof=1)
    annual = nav[-1]**(252/len(x))-1
    dd = (nav/np.maximum.accumulate(nav)-1).min()
    return dict(annual_return=annual, annual_volatility=vol*np.sqrt(252),
                sharpe=x.mean()/vol*np.sqrt(252) if vol>1e-12 else np.nan,
                max_drawdown=dd,calmar=annual/-dd if dd<0 else np.nan,
                turnover_daily=turn.mean(),cumulative_return=nav[-1]-1)


def backtest(alpha, r, dates, groups, hold=5):
    """每个袖套初始资金1/hold；每天轮换一个袖套，其余持仓自然漂移。
    日收益按原脚本 signal_date 口径标记；实际 VWAP 交易在 T+1，估值到 T+2。
    回测最后不再开新仓，已开仓持满 hold 日；不计最后估值后清仓费用。
    """
    n_days, n = alpha.shape
    g = groups+1
    pos = np.zeros((hold,g,n))  # 签名市值，多空组合现金隐含在净资产中
    equity = np.full((hold,g),1./hold)
    rets, turns, missing = [], [], []
    for k, rr in enumerate(r[:n_days+hold-1]):
        sleeve = k%hold
        pre = equity.sum(axis=0)
        old = pos[sleeve].copy()
        # 到期袖套才调仓；末端无新信号时到期退出为现金。
        pos[sleeve] = equity[sleeve,:,None]*weights(alpha[k],groups) if k<n_days else 0.
        turn = .5*np.abs(pos[sleeve]-old).sum(axis=1)/pre
        bad = ~np.isfinite(rr)
        rr = np.where(bad,0.,rr)
        exposure = np.abs(pos[:,:,bad]).sum(axis=(0,2))/pre
        equity += pos@rr
        if (equity<=0).any(): raise ValueError('袖套净资产非正')
        pos *= (1+rr)[None,None,:]
        rets.append(equity.sum(axis=0)/pre-1)
        # 不将初始分批建仓和末端清仓混入稳态日均换手。
        turns.append(turn if hold<=k<n_days else np.full(g,np.nan))
        missing.append(exposure)
    names = [f'G{i+1}' for i in range(groups)]+['LongShort']
    frames = [pd.DataFrame(a,index=dates[:len(rets)],columns=names) for a in (rets,turns,missing)]
    return frames


def run(root, models_dir, output, start, end, groups=10, zscore=False, extra=()):
    root, models_dir, output = map(Path,(root,models_dir,output))
    d = dates_of(root/'factor_trade_dates.npy')
    ticks, ids, codes = ticks_of(root/'stock_tick.npy')
    raw = mmap(root/'vwap_ret.bin','<f8',(len(d),len(ticks)))
    folders = {m:models_dir/f'{m}_run'/m for m in MODELS}
    for item in extra:
        name, sep, path = item.partition('=')
        if not sep or not name or name in folders or name=='equal_signal' or Path(name).name!=name or name in ('.','..'):
            raise ValueError(f'额外模型格式应为 NAME=DIR，且名称唯一: {item}')
        folders[name] = Path(path)
    common_d = d[(d>=pd.Timestamp(str(start)))&(d<=pd.Timestamp(str(end)))]
    common_c = codes
    sources = {}
    for name,p in folders.items():
        ds = dates_of(p/'alpha_dates.npy'); ts, ix, cs = ticks_of(p/'alpha_ticks.npy')
        a = np.load(p/'alpha.npy',mmap_mode='r')
        if a.shape!=(len(ds),len(ts)): raise ValueError(f'{name}: alpha 形状异常')
        common_d = common_d.intersection(ds); common_c = common_c.intersection(cs)
        sources[name] = (a,ds,ix,cs)
    t = d.get_indexer(common_d)
    t = t[t+6<len(d)]
    if not len(t) or np.any(np.diff(t)!=1) or len(common_c)<groups: raise ValueError('共同信号日不足或不连续，或共同股票不足')
    common_d = d[t]
    cols = ids[codes.get_indexer(common_c)]
    alphas = {}
    for name,(a,ds,ix,cs) in sources.items():
        alphas[name] = np.asarray(a[np.ix_(ds.get_indexer(common_d),ix[cs.get_indexer(common_c)])],dtype=float)
    # 原始等权与旧 signal_equal_weight.py 一致：所有原始因子（含未进入模型的域）。
    factors = np.load(root/'factor_name.npy',allow_pickle=True)
    signal = mmap(root/'signal.bin','<f4',(len(d),len(factors),len(ticks)))
    alphas = {'equal_signal':np.stack([equal_signal(signal[i][:,cols],zscore) for i in t]),**alphas}
    # 仅按当日信号有效性筛选股票，不能使用未来收益来选组。
    valid_signal = np.logical_and.reduce([np.isfinite(a) for a in alphas.values()])
    for a in alphas.values(): a[~valid_signal]=np.nan
    # ret[t+1] = VWAP[t+2]/VWAP[t+1]-1，五日收益由连续5个单日收益复合。
    rr = np.asarray(raw[np.ix_(np.arange(t[0]+1,t[-1]+6),cols)],dtype=float)
    rr[~np.isfinite(rr)] = np.nan
    y1 = rr[:len(t)]
    y5 = np.prod(np.stack([1+rr[k:k+len(t)] for k in range(5)]),axis=0)-1
    valid_ic = valid_signal & np.isfinite(y1) & np.isfinite(y5)
    output.mkdir(parents=True,exist_ok=True)
    print(f'{common_d[0].date()} ~ {common_d[-1].date()}, signal_days={len(t)}, common_stocks={len(cols)}',flush=True)
    ic_rows, perf_rows, navs = [],[],{}
    for name,a in alphas.items():
        p = output/name; p.mkdir(exist_ok=True)
        daily = pd.DataFrame([(*ic(x,u,v),*ic(x,w,v),int(v.sum()),int(s.sum()))
                              for x,u,w,v,s in zip(a,y1,y5,valid_ic,valid_signal)],
                             index=common_d.rename('signal_date'),columns=['ic_1d','rankic_1d','ic_5d','rankic_5d','n_label','n_signal'])
        daily.to_csv(p/'daily_ic.csv')
        for h in (1,5):
            x = daily[[f'ic_{h}d',f'rankic_{h}d']]
            mu, sd = x.mean(),x.std()
            ic_rows.append(dict(model=name,horizon=h,mean_ic=mu.iloc[0],mean_rankic=mu.iloc[1],icir_daily=mu.iloc[0]/sd.iloc[0] if sd.iloc[0]>0 else np.nan,rankicir_daily=mu.iloc[1]/sd.iloc[1] if sd.iloc[1]>0 else np.nan,evaluated_days=x.iloc[:,1].notna().sum()))
        r, turn, missing = backtest(a,rr,d[t[0]:t[-1]+5].rename('signal_date'),groups,5)
        nav = (1+r).cumprod(); navs[name] = nav
        perf = pd.DataFrame({c:performance(r[c],turn[c]) for c in r}).T
        perf['missing_return_weight_mean'] = missing.mean(); perf.index.name='portfolio'
        perf_rows.append(perf.reset_index().assign(model=name))
        for file,frame in [('daily_returns',r),('daily_turnover',turn),('missing_return_weight',missing),('nav',nav),('performance',perf)]: frame.to_csv(p/f'{file}.csv')
        plot = pd.concat([pd.DataFrame(1.,index=[nav.index[0]-pd.Timedelta(days=1)],columns=nav.columns),nav])
        ax = plot.iloc[:,:groups].plot(figsize=(12,6),title=f'{name}: 5-day holding, equal weight')
        ax.set_ylabel('NAV'); ax.grid(alpha=.2); ax.figure.tight_layout(); ax.figure.savefig(p/'group_returns.png',dpi=150); plt.close(ax.figure)
        print(name, '5d RankIC=',round(mu.iloc[1],5),flush=True)
    summary=pd.DataFrame(ic_rows); perf=pd.concat(perf_rows,ignore_index=True)
    summary.to_csv(output/'ic_summary.csv',index=False); perf.to_csv(output/'performance.csv',index=False)
    for c,file in [('LongShort','longshort_comparison'),(f'G{groups}','longonly_comparison')]:
        frame = pd.DataFrame({m:v[c]-1 for m,v in navs.items()})
        frame = pd.concat([pd.DataFrame(0.,index=[frame.index[0]-pd.Timedelta(days=1)],columns=frame.columns),frame])
        frame.to_csv(output/f'{file}.csv')
        ax=frame.plot(figsize=(12,6),title=f'{c}: 5-day holding, staggered sleeves'); ax.grid(alpha=.2); ax.set_ylabel('Cumulative return'); ax.figure.tight_layout(); ax.figure.savefig(output/f'{file}.png',dpi=150); plt.close(ax.figure)
    print('\nIC summary:\n',summary.round(6).to_string(index=False),flush=True)
    print('\n5-day long-short:\n',perf[perf.portfolio=='LongShort'].round(6).to_string(index=False),flush=True)
    if perf.missing_return_weight_mean.max()>0: print('WARNING: 缺失单日收益按零估值，检查缺失敞口。',flush=True)
    return summary,perf


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--models-dir',type=Path,default=Path('./outputs/v3_huber_711'))
    p.add_argument('--output',type=Path,default=Path('./outputs/v3_huber_backtest_5d'))
    p.add_argument('--start',default='2024-01-02'); p.add_argument('--end',default='2024-12-27')
    p.add_argument('--groups',type=int,default=10); p.add_argument('--zscore',action='store_true')
    p.add_argument('--extra-model',action='append',default=[],metavar='NAME=DIR')
    a=p.parse_args()
    if a.groups<2: p.error('groups 至少为2')
    run(a.root,a.models_dir,a.output,a.start,a.end,a.groups,a.zscore,a.extra_model)
