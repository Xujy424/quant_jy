"""全因子残差 GRU：复用 DeepAlpha_v3 prepared 缓存和 Trainer，不修改原模型。"""
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


class ResidualGRU(nn.Module):
    def __init__(self, dims, hidden=128, layers=2, dropout=.1):
        super().__init__()
        p, f, s = dims
        # 分块线性投影之和等价于拼接全特征后做一次 Linear，避免复制大输入张量。
        self.pv_proj = nn.Linear(p, hidden, bias=False)
        self.fund_proj = nn.Linear(f, hidden)
        self.input_norm = nn.LayerNorm(hidden)
        self.grus = nn.ModuleList(nn.GRU(hidden, hidden, batch_first=True) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        # 相同 seed 时公共参数初始化一致；状态分支初始为零，便于控制变量。
        self.state_proj = nn.Linear(s, hidden, bias=False) if s else None
        if self.state_proj is not None:
            nn.init.zeros_(self.state_proj.weight)

    def forward(self, x_pv, x_fund, industry, padding, fund_valid, state=None):
        h = self.pv_proj(x_pv) + self.fund_proj(x_fund)
        if self.state_proj is not None:
            h = h + self.state_proj(state).unsqueeze(0)
        h = self.input_norm(h)
        # 将有效时间步稳定移至前面，保留时间顺序；单向 GRU 的有效输出不受右侧填充影响。
        # 只搬运低维隐层，不搬运高维原始特征，不进行 CPU lengths 同步。
        order = torch.argsort(padding.to(torch.int32), dim=1, stable=True)
        h = h.gather(1, order.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        lengths = (~padding).sum(dim=1)
        for gru, norm in zip(self.grus, self.norms):
            z, _ = gru(h.contiguous())
            h = norm(h + self.drop(z))
        last = h[torch.arange(h.size(0), device=h.device), (lengths - 1).clamp_min(0)]
        last = last.masked_fill(lengths[:, None] == 0, 0.)
        return self.head(last).squeeze(-1)


def metadata(p, t):
    """沿用信号日股票池；任一因子域有效即为有效历史步，不使用未来标签筛选。"""
    start = t - p.cfg.lookback + 1
    ids = np.flatnonzero(p.active[t])
    pad = ~(p.pv_valid[start:t+1, ids] | p.fund_valid[start:t+1, ids])
    batch = dict(padding=torch.from_numpy(np.ascontiguousarray(pad.T)),
                 fund_valid=torch.from_numpy(p.fund_valid[t, ids]), industry=(),
                 state=torch.from_numpy(np.array(p.state[start:t+1], copy=True)),
                 y=torch.from_numpy(p.label[t, ids]),
                 ids=torch.from_numpy(p.stock_ids[ids]), date_idx=t)
    return ids, batch


def make_loaders(pool, cfg, device):
    # 延用当前 v3 的分块随机顺序、pinned memory、有界预取及 GPU cache 开关。
    from dataset.dataloader import DailyDataset, DailyLoader, BlockLoader, _pin, _prefetch

    class AllDataset(DailyDataset):
        def __getitem__(self, i):
            p = self.pool
            t = int(self.indices[i]); start = t - p.cfg.lookback + 1
            ids, b = metadata(p, t)
            b['x_pv'] = torch.from_numpy(np.ascontiguousarray(p.pv[start:t+1, ids].transpose(1,0,2)))
            b['x_fund'] = torch.from_numpy(np.ascontiguousarray(p.fund[start:t+1, ids].transpose(1,0,2)))
            return b

    class AllBlockLoader(BlockLoader):
        def _read_block(self, days):
            p = self.dataset.pool
            start = int(days.min()) - p.cfg.lookback + 1
            end = int(days.max()) + 1
            pv = self._host(p.pv[start:end]); fund = self._host(p.fund[start:end])
            samples = []
            for day in days:
                ids, b = metadata(p, int(day)); ids = torch.from_numpy(ids)
                if self.pin:
                    ids = ids.pin_memory(); b = _pin(b)
                samples.append((ids,b))
            return start,pv,fund,samples

        def __iter__(self):
            l = self.dataset.pool.cfg.lookback
            for start, host_pv, host_fund, samples in _prefetch(self._blocks(), self._read_block, self.cfg.prefetch):
                pv = host_pv.to(self.device, non_blocking=self.pin).transpose(0,1).contiguous()
                fund = host_fund.to(self.device, non_blocking=self.pin).transpose(0,1).contiguous()
                for ids, meta in samples:
                    b = dict(meta); ix = ids.to(self.device, non_blocking=self.pin)
                    end = b['date_idx'] - start + 1
                    b['x_pv'] = pv[:,end-l:end].index_select(0,ix).contiguous()
                    b['x_fund'] = fund[:,end-l:end].index_select(0,ix).contiguous()
                    yield b
                    del b
                del pv,fund,host_pv,host_fund,samples

    device = torch.device(device)
    use_cache = device.type == 'cuda' and os.getenv('DEEPALPHA_GPU_CACHE','1') != '0'
    print('data loader:', 'all-factor GPU block cache' if use_cache else 'all-factor daily CPU', flush=True)
    return [AllBlockLoader(AllDataset(pool,ix), i==0,cfg,device) if use_cache
            else DailyLoader(AllDataset(pool,ix),i==0,cfg,pin=device.type=='cuda')
            for i,ix in enumerate(pool.split())]


def main():
    from config import Config
    from dataset import DataPool
    from trainer import fit, seed_all, device_for
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state',action='store_true',help='逐历史日加入市场状态')
    p.add_argument('--layers',type=int,choices=(2,3),default=2)
    for k in ('root','prepared-dir','output'): p.add_argument('--'+k,type=Path)
    for k in ('train-end','valid-end','test-end','device'): p.add_argument('--'+k)
    for k in ('lookback','hidden','epochs','patience','seed','state-lag','shuffle-block'): p.add_argument('--'+k,type=int)
    p.add_argument('--horizon',type=int,choices=(1,5))
    p.add_argument('--loss',choices=('pairwise','mse','rmse','mae','huber'),default='huber')
    p.add_argument('--no-amp',action='store_true'); p.add_argument('--no-prefetch',action='store_true')
    a=p.parse_args(); c=Config()
    for group,keys in [(c.data,('root','prepared_dir','train_end','valid_end','test_end','lookback','horizon','state_lag')),
                       (c.model,('hidden','layers')),
                       (c.train,('output','device','epochs','patience','seed','shuffle_block','loss'))]:
        for k in keys:
            v=getattr(a,k)
            if v is not None: setattr(group,k,v)
    if a.no_amp: c.train.amp=False
    if a.no_prefetch: c.train.prefetch=False
    if min(c.data.lookback,c.model.hidden,c.train.epochs,c.train.patience,c.train.shuffle_block)<1: p.error('参数必须为正')
    name=f'gru{a.layers}_{"state" if a.state else "base"}'
    device=device_for(c.train); pool=DataPool(c.data,use_state=a.state)
    seed_all(c.train.seed)
    model=ResidualGRU(pool.dims,c.model.hidden,a.layers,c.model.dropout)
    out=Path(c.train.output)/name; out.mkdir(parents=True,exist_ok=True)
    settings=asdict(c); settings.update(model_name=name,use_state=a.state,prepared_metadata=pool.meta)
    (out/'config.json').write_text(json.dumps(settings,default=str,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{name}: dims={pool.dims}, split={[len(i) for i in pool.split()]}, parameters={sum(p.numel() for p in model.parameters())}',flush=True)
    result=fit(model,make_loaders(pool,c.train,device),c.train,out,pool)
    pd.DataFrame([dict(model=name,**result)]).to_csv(Path(c.train.output)/'comparison.csv',index=False)


if __name__=='__main__': main()
