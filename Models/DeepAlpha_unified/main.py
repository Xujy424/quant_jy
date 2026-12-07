"""统一命令行入口。"""
import argparse
import importlib
import json
from dataclasses import asdict
from pathlib import Path
import pandas as pd
from config import Config
from data import Store,build_loaders
from train import fit,seed_all


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['base','concat','film','moe','all','moe_static'],default='base')
    p.add_argument('--root',type=Path); p.add_argument('--industry-file'); p.add_argument('--universe-file'); p.add_argument('--state-dir',type=Path)
    p.add_argument('--state-lag',type=int)
    p.add_argument('--horizon',type=int,choices=[1]); p.add_argument('--execution-lag',type=int); p.add_argument('--lookback',type=int)
    p.add_argument('--loss',choices=['pairwise','mse','rmse','mae','huber']); p.add_argument('--epochs',type=int); p.add_argument('--device'); p.add_argument('--seed',type=int); p.add_argument('--output',type=Path)
    p.add_argument('--train-end'); p.add_argument('--valid-end'); p.add_argument('--test-end'); p.add_argument('--hidden',type=int); p.add_argument('--no-zscore',action='store_true'); p.add_argument('--no-amp',action='store_true')
    a=p.parse_args(); c=Config()
    for group, keys in [(c.data,('root','industry_file','universe_file','state_dir','state_lag','horizon','execution_lag','lookback','train_end','valid_end','test_end')),(c.model,('hidden',)),(c.train,('loss','epochs','device','seed','output'))]:
        for k in keys:
            v=getattr(a,k)
            if v is not None: setattr(group,k,v)
    if a.no_zscore: c.data.cross_section_zscore=False
    if a.no_amp: c.train.amp=False
    models=['base','concat','film','moe'] if a.model=='all' else [a.model]
    store=Store(c.data,use_state=any(m not in ('base','moe_static') for m in models))
    print('input dimensions:',store.dims,'split:',[len(i) for i in store.split()])
    results=[]
    for name in models:
        seed_all(c.train.seed); c.model.moe_static=name=='moe_static'
        module=importlib.import_module('model_'+('moe' if c.model.moe_static else name))
        model=module.Model(store.dims,c.data.lookback,c.model)
        out=c.train.output/name; out.mkdir(parents=True,exist_ok=True)
        (out/'config.json').write_text(json.dumps(asdict(c),default=str,ensure_ascii=False,indent=2),encoding='utf-8')
        result=fit(model,build_loaders(store,c.train),c.train,out,store); results.append(dict(model=name,**result))
    pd.DataFrame(results).to_csv(c.train.output/'comparison.csv',index=False)


if __name__=='__main__': main()
