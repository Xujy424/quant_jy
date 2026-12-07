"""统一训练、验证与预测。损失为回归或随机采样 Pairwise，IC仅评价。"""
import random
from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from losses import loss_fn
from .metrics import metrics

INPUTS=('x_pv','x_fund','industry','padding','fund_valid','state')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def device_for(cfg):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg.device=='auto' else cfg.device)


def forward(model,batch,device):
    inputs = {k:batch[k].to(device,non_blocking=True) for k in INPUTS if k != "industry"}
    inputs["industry"] = tuple(ix.to(device,non_blocking=True) for ix in batch["industry"])
    return model(**inputs)


def progress(loader, phase):
    """按交易日显示进度，不改变取数顺序、损失或梯度计算。"""
    total=len(loader); start=perf_counter()
    print(f'{phase}: 0/{total}，开始读取首个交易日',flush=True)
    for i,b in enumerate(loader,1):
        yield b
        if i==1 or i%50==0 or i==total:
            elapsed=perf_counter()-start
            print(f'{phase}: {i}/{total} ({i/total:.1%}), '
                  f'elapsed={elapsed:.1f}s, avg={elapsed/i:.2f}s/day',flush=True)


def train_epoch(model,loader,opt,scaler,cfg,device):
    model.train(); opt.zero_grad(set_to_none=True)
    losses=[]; pending=[]; dates=[]
    use_amp=cfg.amp and device.type=='cuda'
    def step():
        # 每个梯度累积组统一检查，非有限损失绝不进入 optimizer.step。
        values=torch.stack(pending)
        finite=torch.isfinite(values)
        if not finite.all().item():
            bad=[t for t,ok in zip(dates,finite.cpu().tolist()) if not ok]
            raise FloatingPointError(f'训练损失非有限: date_idx={bad}')
        n=len(pending)
        scaler.unscale_(opt)
        if n!=cfg.accum:
            for p in model.parameters():
                if p.grad is not None: p.grad.mul_(cfg.accum/n)
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        pending.clear(); dates.clear()
    for b in progress(loader, "train"):
        if b['y'].numel()<2: continue
        with torch.autocast(device_type=device.type,enabled=use_amp,dtype=torch.float16):
            pred=forward(model,b,device)
        loss=loss_fn(pred,b['y'].to(device,non_blocking=True),cfg)
        if loss is None: continue
        scaler.scale(loss/cfg.accum).backward()
        value=loss.detach(); losses.append(value); pending.append(value); dates.append(b['date_idx'])
        if len(pending)==cfg.accum: step()
    if pending: step()
    if not losses: raise ValueError('训练集没有有效损失，请检查标签及股票池')
    # 不逐日 float(loss)：整个 epoch 只回传一次损失序列，保持原 FP64 均值口径。
    return float(torch.stack(losses).cpu().numpy().mean(dtype=np.float64))


@torch.inference_mode()
def evaluate(model,loader,device,store=None,output=None):
    model.eval(); rows=[]; daily_alpha=[]; days=[]; gates=[]
    for b in progress(loader, "test" if output is not None else "valid"):
        t=b['date_idx']; ids=b['ids'].numpy()
        pred=forward(model,b,device).float().cpu().numpy() if len(ids) else np.empty(0,np.float32)
        ic,ric=metrics(pred,b['y'].numpy()); rows.append((t,ic,ric,int(np.isfinite(b['y'].numpy()).sum())))
        if output is not None:
            # 恢复原始股票轴，包括无效及填充位置，方便后续回测对齐。
            a=np.full(len(store.ticks),np.nan,np.float32); a[ids]=pred; daily_alpha.append(a); days.append(t)
            if hasattr(model,'weights'): gates.append(model.weights(b['state'].to(device)).cpu().numpy())
    frame=pd.DataFrame(rows,columns=['date_idx','ic','rankic','n_label'])
    if store is not None: frame['date']=store.dates[frame.date_idx.to_numpy(dtype=int)]
    if output is not None:
        output=Path(output); np.save(output/'alpha.npy',np.stack(daily_alpha)); np.save(output/'alpha_dates.npy',store.dates[days]); np.save(output/'alpha_ticks.npy',store.ticks)
        frame.to_csv(output/'daily_metrics.csv',index=False)
        if gates: np.save(output/'gate_weights.npy',np.stack(gates))
    return frame


def fit(model,loaders,cfg,output,store):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    device=device_for(cfg)
    print(f"device={device}, amp={cfg.amp and device.type=='cuda'}",flush=True)
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    scaler=torch.amp.GradScaler('cuda',enabled=cfg.amp and device.type=='cuda')
    best=-np.inf; bad=0; logs=[]; best_epoch=0
    for epoch in range(1,cfg.epochs+1):
        print(f"Epoch {epoch}/{cfg.epochs}",flush=True)
        loss=train_epoch(model,loaders[0],opt,scaler,cfg,device)
        val=evaluate(model,loaders[1],device)
        ic,ric=val.ic.mean(),val.rankic.mean()
        logs.append({'epoch':epoch,'train_loss':loss,'valid_ic':ic,'valid_rankic':ric})
        pd.DataFrame(logs).to_csv(output/'train_log.csv',index=False)
        print(f'epoch={epoch:03d} loss={loss:.6f} valid_ic={ic:.5f} valid_rankic={ric:.5f}',flush=True)
        if np.isfinite(ric) and ric>best:
            best=ric; bad=0; best_epoch=epoch; torch.save(model.state_dict(),output/'best_model.pt')
        else: bad+=1
        if bad>=cfg.patience:
            print(f'early stopping: epoch={epoch}, best_epoch={best_epoch}',flush=True); break
    if not np.isfinite(best): raise ValueError('验证集 RankIC 全为空，请检查数据')
    model.load_state_dict(torch.load(output/'best_model.pt',map_location=device,weights_only=True))
    test=evaluate(model,loaders[2],device,store,output)
    result={'IC':test.ic.mean(),'RankIC':test.rankic.mean(),'ICIR_daily':test.ic.mean()/test.ic.std() if test.ic.std()>0 else np.nan,'RankICIR_daily':test.rankic.mean()/test.rankic.std() if test.rankic.std()>0 else np.nan,'valid_rankic_best':best,'best_epoch':best_epoch,'parameters':sum(p.numel() for p in model.parameters()),'evaluated_days':int(test.rankic.notna().sum())}
    pd.DataFrame([result]).to_csv(output/'metrics.csv',index=False); print(result,flush=True)
    return result
