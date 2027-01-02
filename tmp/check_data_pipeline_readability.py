"""CPU comparison of metadata readers, tensor batches and shared block lifetimes."""
import copy
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from CalcAlpha.Models.config import Config
from CalcAlpha.Models.dataset import PanelDataset
from CalcAlpha.Models.dataloader import PanelLoader,SharedBlocks
from CalcAlpha.Models.main import data_view


def previous(name):
    spec=importlib.util.spec_from_file_location('before_'+name,ROOT/'tmp'/f'{name}_before_readability.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


old_data=previous('dataset');old_loader=previous('dataloader')
torch.set_num_threads(2)
rng=np.random.default_rng(28);d,n=18,6
dates=np.arange('2020-01-01','2020-01-19',dtype='datetime64[D]')
ticks=np.array([str(i+1).zfill(6) for i in range(n)])
path=ROOT/'tmp/data_pipeline_readability_check';path.mkdir(exist_ok=True)
active=np.ones((d,n),dtype=bool);active[4,2:4]=False;active[6]=False
coverage=np.ones((d,2),dtype=np.float32);coverage[:10,1]=0
arrays=dict(dates=dates,ticks=ticks,stock_ids=np.arange(n),active=active,
            pv=rng.normal(size=(d,n,3)).astype(np.float32),fund=rng.normal(size=(d,n,2)).astype(np.float32),
            state=rng.normal(size=(d,2)).astype(np.float32),valid=active.copy(),coverage=coverage,
            label=rng.normal(size=(d,n)).astype(np.float32))
arrays['label'][5,0]=np.nan
arrays['label_mad']=arrays['label']*.5
nodes=[];gp=[0];dp=[0]
for day in range(d):
    groups=[np.array([0,1]),np.array([2,3,4])] if day%3==0 else [np.array([1,4,5])] if day%3==1 else []
    for group in groups:nodes.extend(group);gp.append(len(nodes))
    dp.append(len(gp)-1)
arrays.update(groups_indices=np.array(nodes,dtype=np.int64),groups_group_ptr=np.array(gp),groups_day_ptr=np.array(dp))
for name,array in arrays.items():np.save(path/f'{name}.npy',array)
meta=dict(features={'pv':dict(file='pv.npy',scope='stock',factor_coverage='coverage.npy'),
                    'fund':dict(file='fund.npy',scope='stock'),'state':dict(file='state.npy',scope='market'),
                    'industry_groups':dict(file='groups',layout='groups')},
          masks={'active':dict(file='active.npy'),'pv':dict(file='valid.npy',scope='stock')},
          labels={'1':dict(file='label.npy')})
(path/'metadata.json').write_text(json.dumps(meta),encoding='utf-8')
windows=dict(pv=3,fund=1,state=2,industry_groups=1);masks=dict(pv=3)
before=old_data.PanelDataset(path,1,windows,masks)
after=PanelDataset(path,1,windows,masks)
for key in ('dates','ticks','stock_ids','active','label'):np.testing.assert_array_equal(getattr(before,key),getattr(after,key))
a=before.select_factors(np.arange(3,8));b=after.select_factors(np.arange(3,8))
np.testing.assert_array_equal(a['pv'],b['pv'])
np.testing.assert_array_equal(before.dense['pv'][0][2:9],after.dense['pv'][0][2:9])
file_data=PanelDataset(path/'metadata.json',1,windows,masks)
np.testing.assert_array_equal(file_data.label,after.label)
variant=PanelDataset(path,1,windows,masks,'mad')
np.testing.assert_array_equal(variant.label,arrays['label_mad'])
for a,b in zip(before.split(0,9,13,18),after.split(0,9,13,18)):np.testing.assert_array_equal(a,b)
print('PASS prepared metadata path, factor selection, alternate label and split indices',flush=True)


def clone(value):
    if isinstance(value,torch.Tensor):return value.detach().clone()
    if isinstance(value,dict):return {key:clone(item) for key,item in value.items()}
    if isinstance(value,tuple):return tuple(clone(item) for item in value)
    return value


def equal(a,b):
    if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:equal(a[key],b[key])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)


def collect(loader):return [clone(batch) for batch in loader]


indices=np.array([3,4,5,6,7,8])
for prefetch in (False,True):
    for cache in (False,True):
        for shuffle in (False,True):
            cfg=Config(block_size=3,prefetch=prefetch,seed=7)
            left=old_loader.PanelLoader(before,indices,cfg,'cpu',shuffle=shuffle);left.cache=cache
            right=PanelLoader(after,indices,cfg,'cpu',shuffle=shuffle);right.cache=cache
            equal(collect(left),collect(right))
print('PASS prepared batches: stock/market windows, groups, masks, empty universe and all loader switches',flush=True)


def shared_collect(loader_class,shared_class,data,cfg):
    source=loader_class(data,indices,cfg,'cpu');source.cache=True
    view=data_view(data,dict(windows=dict(pv=1,fund=1)))
    with shared_class(source,2) as shared,ThreadPoolExecutor(max_workers=2) as executor:
        loaders=[loader_class(view_data,indices,cfg,'cpu',host_blocks=shared.consume(i))
                 for i,view_data in enumerate((data,view))]
        futures=[executor.submit(collect,loader) for loader in loaders]
        output=[future.result(timeout=10) for future in futures]
    return output,shared.read_count


for enabled in (False,True):
    cfg=Config(block_size=3,prefetch=enabled)
    left=shared_collect(old_loader.PanelLoader,old_loader.SharedBlocks,before,cfg)
    right=shared_collect(PanelLoader,SharedBlocks,after,cfg)
    equal(left,right)
print('PASS two consumers share each CPU block once, with different requested windows',flush=True)

# 用保留行列和只读原始数组模拟 DataPool，不生成或复制真实 localdata 数据集。
rows,cols=d+2,n+2
close=10+np.arange(rows)[:,None]*.1+np.arange(cols)[None]*.05
raw=dict(close=close.astype(np.float32),volume=np.full((rows,cols),1000,dtype=np.float32),
         minute_price=np.broadcast_to(close[:,None,:],(rows,241,cols)).astype(np.float32))
raw['active']=np.ones((rows,cols),dtype=np.float32);raw['active'][7,2]=np.nan;raw['active'][7,4]=0
for value in raw.values():value.setflags(write=False)
class FakePool:
    def __init__(self,*args,**kwargs):self.axis=SimpleNamespace(trade_dates=dates,ticks=ticks)
    def load(self,name):return raw[name]
raw_meta=dict(source='localdata',features={name:dict(field=name,axes=['date','stock'] if name!='minute_price'
                                                      else ['date','minute','stock'])
                                        for name in ('close','volume','minute_price')},
              masks={},active_field='active',label_field='close',lookback=4)
(path/'local_metadata.json').write_text(json.dumps(raw_meta),encoding='utf-8')
raw_windows={name:1 for name in raw_meta['features']}
with patch('GetData.DataPool',FakePool):
    left=old_data.PanelDataset(path/'local_metadata.json',2,raw_windows)
    right=PanelDataset(path/'local_metadata.json',2,raw_windows)
for day in (0,7,17):
    for name in raw_windows:np.testing.assert_array_equal(left.read_raw(day)[name],right.read_raw(day)[name])
    np.testing.assert_array_equal(left.raw_label(day),right.raw_label(day))
assert right.read_raw(7)['close'].shape==(n,)
assert right.read_raw(7)['minute_price'].shape==(241,n)
assert np.shares_memory(right.read_raw(7)['minute_price'],raw['minute_price'])
for enabled in (False,True):
    cfg=Config(prefetch=enabled)
    a=collect(old_loader.PanelLoader(left,np.array([5,7,8]),cfg,'cpu'))
    b=collect(PanelLoader(right,np.array([5,7,8]),cfg,'cpu'))
    equal(a,b)
    batch=b[-2];assert batch['date_idx']==7 and batch['x']['_warmup'] is False
    assert len(batch['ids'])==n-2 and batch['x']['minute_price'].shape==(241,n)
    staged=b[0]['x']['minute_price'].numpy()
    assert not np.shares_memory(staged,raw['minute_price'])
print('PASS raw daily/minute shape, reserve trimming, tradable mask, labels, warmup and single CPU staging copy',flush=True)
