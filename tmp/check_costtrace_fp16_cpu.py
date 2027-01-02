"""Exercise FP16 autocast and scaled deferred gradients on CPU, without CUDA."""
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from CalcAlpha.Models.config import Config
from CalcAlpha.Models.models.costtrace_vlevel import CostTraceVLevel

torch.set_num_threads(2);torch.manual_seed(11)
n,days=2,42
path=torch.zeros(n,days,4,2,41).half()
path[:,:,:,0]=torch.randint(28,36,(n,days,4,41))
path[:,:,:,1]=torch.rand(n,days,4,41)
meta=torch.zeros(n,days,4,10).half()
meta[...,1]=-.1;meta[...,3]=.5;meta[...,4]=-.2;meta[...,5]=.2
meta[...,6:]=torch.tensor([.8,.1,1.,1.])
valid=torch.zeros(n,days,4,dtype=torch.bool);valid[:,:,0]=True
data=dict(chip=torch.rand(n,days,672).half(),scalar=torch.rand(n,days,28).half(),
          event_path=path,event_meta=meta,event_valid=valid,
          history_valid=torch.ones(n,days,dtype=torch.bool),chip_valid=torch.ones(n,days,dtype=torch.bool))
cfg=Config(hidden=64,dropout=0,costtrace_cache_events=False)
old=CostTraceVLevel(cfg);new=CostTraceVLevel(replace(cfg,costtrace_cache_events=True))
new.load_state_dict(old.state_dict())
predictions=[];scalers=[];optimizers=[]
for model,cached in ((old,False),(new,True)):
    model.train();model.begin_accumulation()
    scaler=torch.amp.GradScaler('cpu',init_scale=128.,enabled=True)
    optimizer=torch.optim.SGD(model.parameters(),lr=.001)
    result=[]
    for day in range(3):
        x={name:value[:,day:day+40] for name,value in data.items()}
        with torch.autocast('cpu',dtype=torch.float16):
            if cached:x['event_content']=model.cached_event_content(x,range(day,day+40))
            output=model(x)
        loss=(output.float()-torch.tensor([-1.,1.])).square().mean()
        scaler.scale(loss/3).backward();result.append(output.detach())
    if cached:model.backward_accumulation()
    scaler.unscale_(optimizer)
    predictions.append(torch.stack(result));scalers.append(scaler);optimizers.append(optimizer)
torch.testing.assert_close(predictions[0],predictions[1],rtol=.01,atol=1e-3)
left=[];right=[]
for (name,a),(_,b) in zip(old.named_parameters(),new.named_parameters()):
    assert (a.grad is None)==(b.grad is None),name
    if a.grad is not None:
        assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all(),name
        left.append(a.grad.flatten());right.append(b.grad.flatten())
a=torch.cat(left);b=torch.cat(right)
relative=(a-b).norm()/a.norm().clamp_min(1e-8)
assert relative<.02,relative
for scaler,optimizer in zip(scalers,optimizers):scaler.step(optimizer);scaler.update()
assert scalers[0].get_scale()==scalers[1].get_scale()
print('PASS CPU FP16 autocast/scaler; relative gradient error=',relative.item(),flush=True)

# 三次有限的 FP16 输出梯度汇总后会超过 65504，检查自适应缩放仍能回传有限梯度。
reference=CostTraceVLevel(cfg);cached=CostTraceVLevel(replace(cfg,costtrace_cache_events=True))
cached.load_state_dict(reference.state_dict())
selected=path[0,0,:1]
for _ in range(3):
    with torch.autocast('cpu',dtype=torch.float16):content=reference.encode_event_paths(selected)
    incoming=torch.zeros_like(content.float());incoming[:,0]=30000.
    content.float().backward(incoming)
cached.begin_accumulation()
value=torch.zeros(1,3,32,requires_grad=True);value.grad=torch.zeros_like(value);value.grad[:,0]=90000.
cached._event_cache[0]=dict(paths=selected,value=value,amp=True,amp_dtype=torch.float16,dtype=torch.float16)
cached.backward_accumulation()
left=[];right=[]
for (name,a),(_,b) in zip(reference.named_parameters(),cached.named_parameters()):
    assert (a.grad is None)==(b.grad is None),name
    if a.grad is not None:
        assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all(),name
        left.append(a.grad.flatten());right.append(b.grad.flatten())
a=torch.cat(left);b=torch.cat(right)
relative=(a-b).norm()/a.norm().clamp_min(1e-8)
assert relative<.02,relative
print('PASS aggregated FP16 gradient >65504; relative gradient error=',relative.item(),flush=True)
