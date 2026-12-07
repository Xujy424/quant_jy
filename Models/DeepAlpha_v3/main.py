"""训练入口：只读 prepared 缓存，不执行任何原始数据预处理。"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import pandas as pd
from config import Config
from dataset import DataPool, build_loaders
from models import build_model, MODELS
from trainer import fit, seed_all, device_for


def run(c, names):
    device = device_for(c.train)
    if device.type=='cuda':
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('指定 CUDA 但当前 PyTorch 无法使用 CUDA')
    pool=DataPool(c.data,use_state=any(n not in ('base','moe_static') for n in names))
    print('input dimensions:',pool.dims,'split:',[len(i) for i in pool.split()],flush=True)
    results=[]
    for name in names:
        seed_all(c.train.seed)
        model=build_model(name,pool.dims,c.data.lookback,c.model)
        out=Path(c.train.output)/name; out.mkdir(parents=True,exist_ok=True)
        settings=asdict(c); settings['model_name']=name
        settings['model']['moe_static']=name=='moe_static'
        settings['prepared_metadata']=pool.meta
        (out/'config.json').write_text(json.dumps(settings,default=str,ensure_ascii=False,indent=2),encoding='utf-8')
        result=fit(model,build_loaders(pool,c.train,device),c.train,out,pool)
        results.append(dict(model=name,**result))
    pd.DataFrame(results).to_csv(Path(c.train.output)/'comparison.csv',index=False)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=[*MODELS,'all'],default='base')
    for k in ('root','prepared-dir','output'): p.add_argument('--'+k,type=Path)
    for k in ('train-end','valid-end','test-end','device'): p.add_argument('--'+k)
    for k in ('lookback','hidden','epochs','patience','seed','state-lag','shuffle-block'): p.add_argument('--'+k,type=int)
    p.add_argument('--horizon',type=int,choices=(1,5))
    p.add_argument('--loss',choices=['pairwise','mse','rmse','mae','huber'])
    p.add_argument('--no-amp',action='store_true'); p.add_argument('--no-prefetch',action='store_true')
    a=p.parse_args(); c=Config()
    for group,keys in [(c.data,('root','prepared_dir','horizon','lookback','train_end','valid_end','test_end','state_lag')),(c.model,('hidden',)),(c.train,('output','device','epochs','patience','seed','loss','shuffle_block'))]:
        for k in keys:
            if getattr(a,k) is not None: setattr(group,k,getattr(a,k))
    if a.no_amp: c.train.amp=False
    if a.no_prefetch: c.train.prefetch=False
    if min(c.train.epochs,c.train.patience,c.train.accum,c.train.pairs,c.train.shuffle_block,c.model.hidden)<1: p.error('训练参数必须为正')
    run(c,['base','concat','film','moe'] if a.model=='all' else [a.model])


if __name__=='__main__': main()
