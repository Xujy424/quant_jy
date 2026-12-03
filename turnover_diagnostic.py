import numpy as np
import pandas as pd
from GetData import DataPool
from SingleFactorTest.base.factorbase import FactorBase
p=DataPool(); dates=pd.DatetimeIndex(p.axis.trade_dates); dates=dates[dates >= '2020-01-01']
def read(f): return pd.DataFrame(p.read(f,dates[-1],dates[0]),index=dates,columns=p.axis.ticks)
b=FactorBase('smart_money',direction=-1); b.dates=dates; b.ticks=p.axis.ticks
b.raw_alpha=read('factor_pool/smart_money'); b.pct=read('d_essentials/pct')*.01
b.fields={k:read(v) for k,v in {'tradable_t':'basic/tradable_t','industry':'industry/industry','market_cap':'d_essentials/circ_mv'}.items()}
u=b.fields['tradable_t'].eq(1); b.domain_masks={'universe':u}; b.process_alpha(); b.cal_groups(horizon=1)
def weights(x):
 r=x.rank(axis=1,method='average'); c=x.count(axis=1); g=np.ceil(r.sub(.5).div(c.replace(0,np.nan),axis=0)*10).clip(1,10)
 l=g.eq(10); s=g.eq(1); return l.div(l.sum(axis=1).replace(0,np.nan),axis=0).fillna(0)-s.div(s.sum(axis=1).replace(0,np.nan),axis=0).fillna(0)
w=weights(b.alpha); turn=w.diff().abs().sum(axis=1)/2
print('TOP',turn.loc['2021':].nlargest(8).to_string())
for d in turn.loc['2021':].nlargest(5).index:
 i=dates.get_loc(d); prev=dates[i-1]; delta=(w.loc[d]-w.loc[prev]).abs()/2; changed=u.loc[d]!=u.loc[prev]; common=u.loc[d]&u.loc[prev]
 print('DETAIL',str(d.date()),'universe',int(u.loc[prev].sum()),int(u.loc[d].sum()),'pool_change_contribution',round(delta[changed].sum(),4),'total',round(delta.sum(),4),'raw_spearman_common',round(b.raw_alpha.loc[prev,common].corr(b.raw_alpha.loc[d,common],method='spearman'),4),'alpha_spearman',round(b.alpha.loc[prev,common].corr(b.alpha.loc[d,common],method='spearman'),4))
p.close()
