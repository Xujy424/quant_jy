"""Compare dense/sparse CostTrace encoding on CPU, including parameter gradients."""
import gc
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from CalcAlpha.Models.config import Config
from CalcAlpha.Models.models.costtrace_vlevel import CostTraceVLevel, CostTraceFeatureStream
from CalcAlpha.Models.data.costtrace import CostTraceConfig

spec=importlib.util.spec_from_file_location('costtrace_before',ROOT/'tmp/costtrace_speed_before.py')
before=importlib.util.module_from_spec(spec)
spec.loader.exec_module(before)
torch.set_num_threads(2)
torch.manual_seed(42)


def features(n, density):
    path=torch.zeros(n,40,4,2,41)
    path[:,:,:,0]=torch.randint(-1,2,(n,40,4,41)).cumsum(-1).add(32).clamp(0,63)
    path[:,:,:,1]=torch.rand(n,40,4,41)
    meta=torch.zeros(n,40,4,10)
    meta[...,1]=-.1;meta[...,3]=.5;meta[...,4]=-.2;meta[...,5]=.2
    meta[...,6:]=torch.tensor([.8,.1,1.,1.])
    return dict(chip=torch.rand(n,40,672).half(),scalar=torch.rand(n,40,28).half(),
                history_valid=torch.ones(n,40,dtype=torch.bool),
                chip_valid=torch.ones(n,40,dtype=torch.bool),event_path=path.half(),
                event_meta=meta,event_valid=torch.rand(n,40,4)<density)


def train_step(model,x):
    model.zero_grad(set_to_none=True)
    start=perf_counter()
    output=model(x)
    loss=(output-torch.linspace(-1,1,len(output))).square().mean()
    loss.backward()
    return output.detach(),perf_counter()-start


report=dict(device='cpu',threads=2,hidden=128,lookback=40,checkpoint=True,
            data='Controlled synthetic event occupancy; NN forward+backward only, excluding IO/features',
            cases=[])
cases = ((32,.8),) if '--representative' in sys.argv else ((8,0.),(8,.25),(8,1.),(32,.25),(32,1.))
for n,density in cases:
    x=features(n,density)
    cfg=Config(hidden=128,dropout=0,amp=False,costtrace_chunk_size=512)
    old=before.CostTraceVLevel(cfg)
    new=CostTraceVLevel(cfg)
    new.load_state_dict(old.state_dict())
    old.train();new.train()
    old_output,_=train_step(old,x)
    new_output,_=train_step(new,x)
    torch.testing.assert_close(new_output,old_output,rtol=2e-5,atol=2e-6)
    max_grad_error=0.
    for (name,a),(other,b) in zip(old.named_parameters(),new.named_parameters()):
        assert name==other and (a.grad is None)==(b.grad is None),name
        if a.grad is not None:
            torch.testing.assert_close(b.grad,a.grad,rtol=2e-4,atol=2e-6,msg=name)
            max_grad_error=max(max_grad_error,(a.grad-b.grad).abs().max().item())
    # Alternate timings to reduce drift from shared CPU load.
    old_times=[];new_times=[]
    for _ in range(3):
        _,duration=train_step(old,x);old_times.append(duration)
        _,duration=train_step(new,x);new_times.append(duration)
    old_opt=torch.optim.AdamW(old.parameters(),lr=1e-4,weight_decay=.05)
    new_opt=torch.optim.AdamW(new.parameters(),lr=1e-4,weight_decay=.05)
    old_opt.step();new_opt.step()
    max_parameter_error=max((a-b).abs().max().item() for a,b in zip(old.parameters(),new.parameters()))
    for (name,a),(_,b) in zip(old.named_parameters(),new.named_parameters()):
        assert torch.isfinite(a).all() and torch.isfinite(b).all(),name
    row=dict(stocks=n,valid_fraction=x['event_valid'].float().mean().item(),
             before_seconds=median(old_times),after_seconds=median(new_times),
             speedup=median(old_times)/median(new_times),max_gradient_error=max_grad_error,
             max_adamw_parameter_error=max_parameter_error)
    report['cases'].append(row)
    print(json.dumps(row),flush=True)
    del old,new,old_opt,new_opt,x
    gc.collect()

# Projection uses Python integer indices rather than CUDA scalar indexing.
dc=CostTraceConfig()
old=before.CostTraceFeatureStream(3,dc,'cpu')
new=CostTraceFeatureStream(3,dc,'cpu')
state=old.snapshot()
state['ring_exists'].fill_(True)
state['ring_known'].uniform_(0,.01)
state['ring_deal'].uniform_(0,.01)
old.restore(state);new.restore(state)
order=list(range(40));close=torch.tensor([10.,11.,12.])
a=old._aligned_history(torch.tensor(order),close)
b=new._aligned_history(order,close)
for left,right in zip(a,b):torch.testing.assert_close(left,right,rtol=0,atol=0)
print('PASS output/gradient closeness, finite AdamW updates and exact history projection',flush=True)
filename = 'costtrace_dense80_speed.json' if '--representative' in sys.argv else 'costtrace_optimization_speed.json'
(ROOT/'tmp'/filename).write_text(json.dumps(report,indent=2),encoding='utf-8')
