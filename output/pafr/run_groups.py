from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from GetData import DataPool
from CalcAlpha.pafr import PAFRFactor,PAFRConfig
from UpdateData.config import get_jy_conn,get_zyyx_conn

out=Path(__file__).resolve().parent
with DataPool() as pool:
 dates=pool.axis.trade_dates
 months=dates.astype('datetime64[M]')
 signals=np.flatnonzero(np.r_[months[1:]!=months[:-1],True])
 signals=signals[(dates[signals]>=np.datetime64('2012-01-01')) & (signals+2<len(dates))]
 factor=PAFRFactor(PAFRConfig(),localdata=pool,connection=get_zyyx_conn(),benchmark_connection=get_jy_conn())
 values=[]
 if (out/"signals.npz").exists():
  saved=np.load(out/"signals.npz")
  assert np.array_equal(saved["dates"],dates[signals[:len(saved["dates"])]] )
  values=list(saved["values"])
 for i,row in enumerate(signals):
  if i < len(values): continue
  try:
   v=factor(dates[row])
  except __import__("pymssql").OperationalError:
   get_jy_conn.cache_clear()
   factor.benchmark_connection=get_jy_conn()
   v=factor(dates[row])
  values.append(v)
  np.savez_compressed(out/'signals.npz',dates=dates[signals[:i+1]],ticks=pool.axis.ticks,values=values)
  print(f'{i+1}/{len(signals)} {dates[row]} valid={np.isfinite(v).sum()}',flush=True)
 np.savez_compressed(out/'signals.npz',dates=dates[signals],ticks=pool.axis.ticks,values=values)
 pct=pool.load('d_essentials/pct')
 daily=np.zeros((len(dates),10)); coverage=[]; ics=[]
 for k,row in enumerate(signals):
  v=values[k]; ids=np.flatnonzero(np.isfinite(v)); ids=ids[np.argsort(v[ids],kind='stable')]
  entry=row+1; end=signals[k+1]+1 if k+1<len(signals) else len(dates)-1
  if len(ids)<10: raise ValueError(f'Insufficient coverage at {dates[row]}')
  forward=np.asarray(pct[entry+1:end+1,:pool.axis.tick_count],float)/100
  if np.isinf(forward).any(): raise ValueError('Infinite returns')
  forward=np.nan_to_num(forward,nan=0.)
  holding=np.prod(1+forward[:,ids],axis=0)-1
  ics.append(pd.Series(v[ids]).corr(pd.Series(holding),method='spearman'))
  coverage.append(len(ids))
  for g,members in enumerate(np.array_split(ids,10)):
   wealth=np.cumprod(1+forward[:,members],axis=0).mean(axis=1)
   daily[entry+1:end+1,g]=wealth/np.r_[1.,wealth[:-1]]-1
 first=signals[0]+1
 frame=pd.DataFrame(daily[first:],index=pd.to_datetime(dates[first:]),columns=[f'G{i}' for i in range(1,11)])
 frame['G10-G1']=frame.G10-frame.G1
 nav=(1+frame).cumprod()
 frame.to_csv(out/'daily_returns.csv');nav.to_csv(out/'group_nav.csv')
 pd.DataFrame({'date':dates[signals],'coverage':coverage,'rank_ic':ics}).to_csv(out/'diagnostics.csv',index=False)
 fig,axes=plt.subplots(2,1,figsize=(12,9),gridspec_kw={'height_ratios':[3,1]})
 for c in nav.columns[:10]:axes[0].plot(nav.index,nav[c],label=c,lw=1.2)
 axes[0].set(title='PAFR: monthly equal-weight deciles (G10 = highest signal)',ylabel='Cumulative NAV (log scale)',yscale='log')
 axes[0].legend(ncol=5); axes[0].grid(alpha=.25)
 axes[1].plot(nav.index,nav['G10-G1'],color='black',label='G10 - G1, daily rebalanced spread')
 axes[1].legend();axes[1].grid(alpha=.25);axes[1].set_ylabel('NAV')
 fig.text(.02,.01,'Signal: month-end close; execution: next trading-day close. Gross returns; no costs or neutralization. Missing daily returns: 0.',fontsize=9)
 fig.tight_layout(rect=[0,.03,1,1]);fig.savefig(out/'group_returns.png',dpi=180)
 years=(frame.index[-1]-frame.index[0]).days/365.25
 summary=pd.DataFrame({'annual_return':nav.iloc[-1]**(1/years)-1,'annual_vol':frame.std()*np.sqrt(252),'max_drawdown':(nav/nav.cummax()-1).min()})
 summary.to_csv(out/'summary.csv')
 print(summary.to_string(),flush=True)
 print('mean_rank_ic',np.nanmean(ics),'mean_coverage',np.mean(coverage),flush=True)
