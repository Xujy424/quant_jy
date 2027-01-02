"""CPU regression checks for the main/trainer readability refactor."""
import contextlib
import importlib.util
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from CalcAlpha.Models import main, trainer
from CalcAlpha.Models.config import Config, FixedSplit, RollingSplit
from CalcAlpha.Models.dataset import PanelDataset
from CalcAlpha.Models.models import build_model, input_spec


def load_before(name):
    spec = importlib.util.spec_from_file_location('before_'+name, ROOT/'tmp/readability_before'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


torch.set_num_threads(1)
before_main, before_trainer = load_before('main'), load_before('trainer')
out = ROOT/'tmp/readability_check'
out.mkdir(exist_ok=True)
data_dir = out/'prepared'
data_dir.mkdir(exist_ok=True)
rng = np.random.default_rng(17)
dates = np.arange('2020-01-01','2020-01-25',dtype='datetime64[D]')
active = np.ones((24,4),dtype=bool)
active[16,2] = False
coverage = np.ones((24,2),dtype=np.float32)
coverage[:8,1] = 0
arrays = dict(dates=dates,ticks=np.array(['000001','000002','000003','000004']),
              stock_ids=np.arange(4),active=active,pv_fund=active.copy(),
              pv=rng.normal(size=(24,4,3)).astype(np.float32),
              fund=rng.normal(size=(24,4,2)).astype(np.float32),
              label=rng.normal(size=(24,4)).astype(np.float32),coverage=coverage)
arrays['label'][3,0] = np.nan
for name,array in arrays.items():
    np.save(data_dir/f'{name}.npy',array)
meta = dict(features={'pv':dict(file='pv.npy',scope='stock',factor_coverage='coverage.npy'),
                      'fund':dict(file='fund.npy',scope='stock')},
            masks={'active':dict(file='active.npy'),
                   'pv_fund':dict(file='pv_fund.npy',scope='stock')},
            labels={'1':dict(file='label.npy')})
(data_dir/'metadata.json').write_text(json.dumps(meta),encoding='utf-8')

# 默认参数与固定/滚动切分保持一致。
old_cfg,new_cfg = before_main.make_config(),main.make_config()
assert asdict(replace(old_cfg,output=new_cfg.output)) == asdict(new_cfg)
spec = input_spec('mlp',2)
data = PanelDataset(data_dir,1,spec['windows'])
fixed = FixedSplit(train_end='2020-01-08',valid_end='2020-01-12',test_end='2020-01-16')
rolling = RollingSplit(first_test='2020-01-13',test_end='2020-01-24',train_days=5,valid_days=3,test_days=6)
for split in (fixed,rolling):
    for old,new in zip(before_main.make_splits(data,split),main.make_splits(data,split)):
        for a,b in zip(old,new):np.testing.assert_array_equal(a,b)
print('PASS unchanged config and fixed/rolling split indices',flush=True)

# 固定与滚动训练走完整 main，比较样本外预测和窗口记录。
for split in (fixed,rolling):
    cfg = Config(data_dir=data_dir,output=out,models=('mlp',),split=split,lookback=2,
                 horizon=1,hidden=8,layers=1,dropout=0,epochs=2,patience=2,accum=3,
                 device='cpu',cpu_threads=1,amp=False,save=False,prefetch=True,block_size=3)
    paths=[]
    for version,module in (('before',before_main),('after',main)):
        current=replace(cfg,output=out/f'{split.mode}_{version}')
        with (out/f'{split.mode}_{version}.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log):
            module.run(current)
        paths.append(current.output/split.mode/'zscore'/'mlp')
    for name in ('alpha.npy','alpha_dates.npy','alpha_ticks.npy'):
        np.testing.assert_array_equal(np.load(paths[0]/name),np.load(paths[1]/name))
    if split.mode=='rolling':
        import pandas as pd
        pd.testing.assert_frame_equal(pd.read_csv(paths[0]/'windows.csv').sort_index(axis=1),
                                      pd.read_csv(paths[1]/'windows.csv').sort_index(axis=1))
    print('PASS main '+split.mode+' predictions match before refactor',flush=True)

# 多模型共享读取：CPU 上同时运行不同输入窗口的 MLP 和 GRU。
cfg=replace(cfg,split=fixed,output=out/'multi',epochs=1)
with (out/'multi.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log):
    result=main.run(cfg,tasks=[dict(model='mlp',device='cpu'),dict(model='gru_base',device='cpu')])
assert len(result)==2 and all(row['predicted_days']==4 for row in result)
print('PASS two-model shared loader and prediction output',flush=True)

# CostTrace：预热、稀疏可交易截面、尾部梯度累积及验证后状态重放。
n,d=3,8
raw_data=PanelDataset.__new__(PanelDataset)
raw_data.dates=dates[:d];raw_data.ticks=np.array(['000001','000002','000003'])
raw_data.stock_ids=np.arange(n);raw_data.active=np.ones((d,n),dtype=bool)
raw_data.active[4,1:]=False
raw_data.horizon=1;raw_data.lookback=40;raw_data.sequential=True
raw_data.meta=dict(label_field='close')
raw_data.raw={}
for name in ('close','volume','amount','low','high','turnover','adjusting_factor','adjusting_const'):
    values={'close':10.,'volume':2410000.,'amount':24100000.,'low':9.,'high':11.,
            'turnover':.1,'adjusting_factor':1.,'adjusting_const':0.}
    raw_data.raw[name]=np.full((d,n),values[name],dtype=np.float32)
for name,value in (('minute_price',10.),('minute_volume',10.),('minute_amount',100.)):
    raw_data.raw[name]=np.full((d,241,n),value,dtype=np.float32)
for stock in range(n):
    for day in range(d):raw_data.raw['close'][day,stock]+=day*(stock+1)*.01
spec=input_spec('costtrace_vlevel',40)
raw_data.windows=spec['windows'];raw_data.mask_windows={}
raw_data.dense={};raw_data.groups={};raw_data.dims={}
splits=(np.arange(3,5),np.array([5]),np.array([6]))
initial=build_model('costtrace_vlevel',{},Config(hidden=64,dropout=0)).state_dict()
outputs=[]
for version,module in (('before',before_trainer),('after',trainer)):
    current=Config(models=('costtrace_vlevel',),hidden=64,dropout=0,epochs=2,patience=2,
                   accum=3,optimizer='sgd',amp=False,device='cpu',prefetch=True)
    model=build_model('costtrace_vlevel',{},current);model.load_state_dict(initial)
    state=dict(name='costtrace_vlevel',cfg=current,device=torch.device('cpu'),model=model,
               data=raw_data,out=out/f'raw_{version}')
    with (out/f'raw_{version}.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log):
        outputs.append(module.run_shared_window([state],raw_data,splits,current))
old_pred=outputs[0]['costtrace_vlevel'][1][1]
new_pred=outputs[1]['costtrace_vlevel'][1][1]
np.testing.assert_allclose(old_pred,new_pred,rtol=3e-5,atol=3e-6)
assert np.isfinite(new_pred).all()
print('PASS CostTrace two-epoch replay/prediction matches before refactor',flush=True)
