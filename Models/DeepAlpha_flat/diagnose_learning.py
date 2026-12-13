import torch
from config import Config
from models import build_model
from losses import loss_fn
torch.set_num_threads(1)
c=Config(hidden=16,heads=2,layers=1,lookback=4,dropout=0.,amp=False)
for name in ('base','concat','film','moe','moe_static','gru_base','gru_state'):
 torch.manual_seed(42)
 gru=name.startswith('gru'); n=48
 x={'pv':torch.randn(n,4,3),'fund':torch.randn(n,4,2) if gru else torch.randn(n,2),'state':torch.randn(4,5) if gru else torch.randn(5),'pv_valid':torch.ones(n,4,dtype=torch.bool),'fund_valid':torch.ones(n,dtype=torch.bool),'pv_fund_valid':torch.ones(n,4,dtype=torch.bool),'industry_fund_groups':(torch.arange(n),)}
 y=x['pv'][:,-1,0]; y=(y-y.mean())/y.std(unbiased=False)
 m=build_model(name,{'pv':3,'fund':2,'state':5},c); opt=torch.optim.AdamW(m.parameters(),lr=.003)
 initial=None
 for step in range(101):
  opt.zero_grad(); p=m(x); loss=loss_fn(p,y,'ccc')
  if initial is None: initial=loss.item()
  if step<100: loss.backward(); opt.step()
 print(name,round(initial,6),round(loss.item(),6), 'pred_std',round(p.std().item(),4),flush=True)
