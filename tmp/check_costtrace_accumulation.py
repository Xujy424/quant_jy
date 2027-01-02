"""CPU correctness and timing for event reuse within gradient accumulation."""
import argparse
import gc
import importlib.util
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from CalcAlpha.Models.config import Config
from CalcAlpha.Models.models.costtrace_vlevel import CostTraceVLevel

spec=importlib.util.spec_from_file_location('round2_before',ROOT/'tmp/costtrace_round2_before.py')
before=importlib.util.module_from_spec(spec);spec.loader.exec_module(before)
torch.set_num_threads(2)
torch.manual_seed(42)


def source(n, days, density):
    paths=torch.zeros(n,days,4,2,41).half()
    paths[:,:,:,0]=torch.randint(-1,2,(n,days,4,41)).cumsum(-1).add(32).clamp(0,63)
    paths[:,:,:,1]=torch.rand(n,days,4,41)
    meta=torch.zeros(n,days,4,10)
    meta[...,1]=-.1;meta[...,3]=.5;meta[...,4]=-.2;meta[...,5]=.2
    meta[...,6:]=torch.tensor([.8,.1,1.,1.])
    return dict(chip=torch.rand(n,days,672).half(),scalar=torch.rand(n,days,28).half(),
                history_valid=torch.ones(n,days,dtype=torch.bool),
                chip_valid=torch.ones(n,days,dtype=torch.bool),event_path=paths,
                event_meta=meta,event_valid=torch.rand(n,days,4)<density)


def block(model, data, count, accumulation, cached, varied=False, scaled=False):
    model.train();model.zero_grad(set_to_none=True)
    scaler=torch.amp.GradScaler('cpu',enabled=scaled,init_scale=128.)
    optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    if cached:model.begin_accumulation()
    predictions=[];cache_bytes=0;image_count=0
    def counter(module, args, output):
        nonlocal image_count
        image_count+=args[0].shape[0]
    hook=model.event_encoder.register_forward_hook(counter)
    start=perf_counter()
    for day in range(count):
        window={name:value[:,day:day+40] for name,value in data.items()}
        window['event_meta']=window['event_meta'].clone()
        window['event_meta'][...,[0,1,2,4,5]]+=day*.002
        n=data['chip'].shape[0]
        ids=torch.arange(n-1 if varied and day%2 else n)
        x={name:value.index_select(0,ids) for name,value in window.items()}
        if cached:
            x['event_content']=model.cached_event_content(window,range(day,day+40),ids)
        torch.manual_seed(1000+day)
        prediction=model(x)
        predictions.append(prediction.detach())
        loss=(prediction-torch.linspace(-1,1,len(ids))).square().mean()
        scaler.scale(loss/accumulation).backward()
    if cached:
        for record in model._event_cache.values():
            for value in record.values():
                if isinstance(value,torch.Tensor):
                    cache_bytes+=value.numel()*value.element_size()
                    if value.grad is not None:cache_bytes+=value.grad.numel()*value.grad.element_size()
        model.backward_accumulation()
        assert model._event_cache is None
    scaler.unscale_(optimizer)
    if count != accumulation:
        for parameter in model.parameters():
            if parameter.grad is not None:parameter.grad.mul_(accumulation/count)
    duration=perf_counter()-start
    hook.remove()
    return predictions,dict(seconds=duration,event_images=image_count,cache_mib=cache_bytes/2**20)


def compare(n,count,accumulation,density,scaled=False):
    data=source(n,40+count-1,density)
    cfg=Config(hidden=64,dropout=.2,amp=False,costtrace_cache_events=True)
    old=before.CostTraceVLevel(cfg);new=CostTraceVLevel(cfg)
    new.load_state_dict(old.state_dict())
    a,_=block(old,data,count,accumulation,False,True,scaled)
    b,stats=block(new,data,count,accumulation,True,True,scaled)
    max_error=0.
    for left,right in zip(a,b):torch.testing.assert_close(right,left,rtol=2e-5,atol=2e-6)
    for (name,left),(_,right) in zip(old.named_parameters(),new.named_parameters()):
        assert (left.grad is None)==(right.grad is None),name
        if left.grad is not None:
            torch.testing.assert_close(right.grad,left.grad,rtol=3e-4,atol=3e-6,msg=name)
            max_error=max(max_error,(left.grad-right.grad).abs().max().item())
    # SGD 不会放大接近零的浮点误差，用于检查整个梯度更新的等价性。
    aopt=torch.optim.SGD(old.parameters(),lr=.01);bopt=torch.optim.SGD(new.parameters(),lr=.01)
    aopt.step();bopt.step()
    for (name,left),(_,right) in zip(old.named_parameters(),new.named_parameters()):
        torch.testing.assert_close(right,left,rtol=2e-5,atol=2e-7,msg=name)
    print(json.dumps(dict(check='gradient_and_update',stocks=n,count=count,accumulation=accumulation,
                          density=density,scaled=scaled,max_gradient_error=max_error,**stats)),flush=True)


parser=argparse.ArgumentParser()
parser.add_argument('--bench',action='store_true')
parser.add_argument('--inference',action='store_true')
parser.add_argument('--stocks',type=int,nargs='+',default=[8,32])
parser.add_argument('--repeats',type=int,default=2)
args=parser.parse_args()
if args.inference:
    n,count=32,20
    data=source(n,40+count-1,.8)
    cfg=Config(hidden=128,dropout=0,amp=False)
    old=before.CostTraceVLevel(cfg);new=CostTraceVLevel(cfg);new.load_state_dict(old.state_dict())
    samples={False:[],True:[]}
    for repeat in range(2):
        outputs=[]
        for model,cached in ((old,False),(new,True)):
            model.eval()
            if cached:model._inference_cache.clear()
            rows=[];start=perf_counter()
            with torch.no_grad():
                for day in range(count):
                    x={name:value[:,day:day+40] for name,value in data.items()}
                    if cached:x['event_content']=model.cached_event_content(x,range(day,day+40),cache=model._inference_cache)
                    rows.append(model(x))
            samples[cached].append(perf_counter()-start);outputs.append(torch.stack(rows))
            print('inference',repeat,'cached',cached,'seconds',samples[cached][-1],flush=True)
        torch.testing.assert_close(outputs[1],outputs[0],rtol=2e-5,atol=2e-6)
        assert len(new._inference_cache)==40
        assert all(not record['value'].requires_grad for record in new._inference_cache.values())
    report=dict(device='cpu',threads=2,stocks=n,lookback=40,target_days=count,
                before_seconds=median(samples[False]),after_seconds=median(samples[True]),
                speedup=median(samples[False])/median(samples[True]),cached_dates=len(new._inference_cache))
    new.load_state_dict(old.state_dict());assert not new._inference_cache
    print(json.dumps(report),flush=True)
    (ROOT/'tmp/costtrace_inference_speed.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
elif not args.bench:
    for density in (0.,.8,1.):compare(3,3,4,density)
    compare(3,3,3,.8,scaled=True)
else:
    report=dict(device='cpu',threads=2,hidden=128,lookback=40,accumulation=16,
                data='Synthetic overlapping windows with 80% valid events; full accumulation backward, excluding IO/features',
                cases=[])
    for n in args.stocks:
        data=source(n,55,.8)
        cfg=Config(hidden=128,dropout=0,amp=False,costtrace_cache_events=True)
        old=before.CostTraceVLevel(cfg);new=CostTraceVLevel(cfg);new.load_state_dict(old.state_dict())
        old_times=[];new_times=[]
        for repeat in range(args.repeats):
            _,old_stats=block(old,data,16,16,False)
            _,new_stats=block(new,data,16,16,True)
            old_times.append(old_stats['seconds']);new_times.append(new_stats['seconds'])
            print('timing',n,'repeat',repeat,old_stats,new_stats,flush=True)
        row=dict(stocks=n,before_block_seconds=median(old_times),after_block_seconds=median(new_times),
                 before_day_seconds=median(old_times)/16,after_day_seconds=median(new_times)/16,
                 speedup=median(old_times)/median(new_times),before_images=old_stats['event_images'],
                 after_images=new_stats['event_images'],cache_mib=new_stats['cache_mib'])
        report['cases'].append(row);print(json.dumps(row),flush=True)
        del old,new,data;gc.collect()
    report['repeats']=args.repeats
    filename='costtrace_accumulation_speed_final.json' if args.repeats!=2 or args.stocks!=[8,32] else 'costtrace_accumulation_speed.json'
    (ROOT/'tmp'/filename).write_text(json.dumps(report,indent=2),encoding='utf-8')
