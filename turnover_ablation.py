exec(open('turnover_diagnostic.py',encoding='utf-8-sig').read().replace('p.close()', '''
from SingleFactorTest.base import maths as m
v=m.transform(b.raw_alpha.where(b.pct.notna())*-1,'asinh')
v=m.neutralize(v,b.fields['industry'],b.fields['market_cap'])
a=pd.DataFrame(m.standardize(v),index=dates,columns=b.ticks)
wo=weights(a.where(u)); to=wo.diff().abs().sum(axis=1)/2
for d in turn.loc['2021':].nlargest(5).index: print('ABLATION',str(d.date()),'current',round(turn[d],4),'preprocess_without_filter_group_with_filter',round(to[d],4))
p.close()
'''))
