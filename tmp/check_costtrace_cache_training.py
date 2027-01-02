"""CPU integration check: raw loader, cache invalidation, tail updates and validation."""
import contextlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from CalcAlpha.Models.config import Config
from CalcAlpha.Models.dataset import PanelDataset
from CalcAlpha.Models.models.costtrace_vlevel import CostTraceVLevel
from CalcAlpha.Models.trainer import run_shared_window


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


old_model=load('old_cache_model',ROOT/'tmp/costtrace_round2_before.py')
old_trainer=load('old_cache_trainer',ROOT/'tmp/trainer_round2_before.py')
torch.set_num_threads(2);torch.manual_seed(19)
n,d=4,49
data=PanelDataset.__new__(PanelDataset)
data.dates=np.arange('2020-01-01','2020-02-19',dtype='datetime64[D]')
data.ticks=np.array(['000001','000002','000003','000004']);data.stock_ids=np.arange(n)
data.active=np.ones((d,n),dtype=bool)
data.active[42,1:]=False;data.active[44]=False
data.sequential=True;data.horizon=1;data.lookback=40
data.meta=dict(label_field='close');data.dense={};data.groups={};data.dims={}
price=(10+torch.randn(d,241,n).cumsum(1)*.01).numpy().astype(np.float32)
volume=np.full_like(price,10)
data.raw=dict(close=price[:,-1].copy(),volume=volume.sum(1)*1000,
              amount=(price*volume).sum(1)*1000,low=price.min(1),high=price.max(1),
              turnover=np.full((d,n),.1,dtype=np.float32),
              adjusting_factor=np.ones((d,n),dtype=np.float32),
              adjusting_const=np.zeros((d,n),dtype=np.float32),
              minute_price=price,minute_volume=volume,minute_amount=price*volume)
splits=(np.arange(40,46),np.array([46]),np.array([47]))
cfg=Config(models=('costtrace_vlevel',),hidden=64,dropout=.2,epochs=2,patience=2,
           accum=3,optimizer='sgd',lr=.01,amp=False,device='cpu',prefetch=True,
           costtrace_cache_events=True)
initial=old_model.CostTraceVLevel(cfg).state_dict()
root=ROOT/'tmp/cache_training_check';root.mkdir(exist_ok=True)
records=[]
for version,model_class,runner in (('before',old_model.CostTraceVLevel,old_trainer.run_shared_window),
                                   ('cached',CostTraceVLevel,run_shared_window)):
    model=model_class(cfg);model.load_state_dict(initial)
    state=dict(name='costtrace_vlevel',model=model,cfg=cfg,data=data,
               device=torch.device('cpu'),out=root/version)
    torch.manual_seed(22)
    with (root/f'{version}.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log):
        result=runner([state],data,splits,cfg)
    records.append((model,result))
    print('completed',version,flush=True)

old,new=records
np.testing.assert_allclose(old[1]['costtrace_vlevel'][1][1],new[1]['costtrace_vlevel'][1][1],rtol=3e-5,atol=3e-6)
for (name,a),(_,b) in zip(old[0].named_parameters(),new[0].named_parameters()):
    torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-7,msg=name)
for column in ('train_loss','valid_loss'):
    a=pd.read_csv(root/'before/train_log.csv')[column]
    b=pd.read_csv(root/'cached/train_log.csv')[column]
    np.testing.assert_allclose(a,b,rtol=3e-5,atol=3e-6)
assert new[0]._event_cache is None or new[0]._event_cache == {}
assert len(new[0]._inference_cache)<=40
assert all(not record['value'].requires_grad for record in new[0]._inference_cache.values())
print('PASS two-epoch raw training, SGD/tail updates, skipped dates, validation and test prediction',flush=True)
