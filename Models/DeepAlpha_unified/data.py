"""按交易日读取 memmap；保持原始股票、因子列顺序，不随机拆分股票。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


def mmap(path, dtype, shape):
    path=Path(path)
    expected=int(np.prod(shape))*np.dtype(dtype).itemsize
    if path.stat().st_size != expected:
        raise ValueError(f'{path}: 文件字节数 {path.stat().st_size} != 预期 {expected}')
    return np.memmap(path, dtype=dtype, mode='r', shape=shape)


def dates_array(path):
    a=np.load(path,allow_pickle=True)
    if a.ndim!=1: raise ValueError(f'{path}: 日期轴必须一维')
    # 同时兼容YYYYMMDD整数和字符串日期。
    d=pd.DatetimeIndex(pd.to_datetime(a.astype(str),errors='raise')).normalize().to_numpy(dtype='datetime64[D]')
    if np.isnat(d).any() or np.any(d[1:]<=d[:-1]): raise ValueError(f'{path}: 日期必须非空且严格递增')
    return d


def load_industry(path, shape):
    """读取已对齐的行业编码，-1 表示未知行业。"""
    return mmap(path, '<i4', shape)


def load_state(cfg, dates):
    folder=cfg.state_path
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    n,m=meta['shape']
    raw=mmap(folder/'market_state.bin','<f4',(n,m))
    md=dates_array(folder/'market_state_dates.npy')
    if len(md)!=n or not np.array_equal(md,dates):
        raise ValueError('市场状态日期轴与因子日期轴不一致')
    if cfg.state_lag not in (0,1): raise ValueError('state_lag 仅支持 0 或 1')
    if meta.get('train_end') != cfg.train_end:
        raise ValueError('训练期截止日期改变，请用 prepare_state.py 重新筛选状态特征')
    aligned=raw if cfg.state_lag==0 else mmap(folder/'market_state_lag1.bin','<f4',(n,m))
    return np.where(np.isfinite(aligned),aligned,0).astype(np.float32)


def normalize(x, zscore, clip):
    """x=[...,N,F]，逐日逐因子截面处理；不使用未来日期或标签。"""
    valid=np.isfinite(x)
    x=np.where(valid,x,0).astype(np.float32,copy=False)
    if zscore:
        count=valid.sum(axis=-2,keepdims=True).clip(min=1)
        mean=x.sum(axis=-2,keepdims=True,dtype=np.float64)/count
        x-=mean.astype(np.float32)
        x[~valid]=0
        sd=np.sqrt(np.sum(np.square(x,dtype=np.float64),axis=-2,keepdims=True,dtype=np.float64)/count).astype(np.float32)
        np.divide(x,np.maximum(sd,1e-6),out=x)
    np.clip(x,-clip,clip,out=x)
    return x


class Store:
    def __init__(self,cfg,use_state=True):
        self.cfg=cfg; root=Path(cfg.root)
        self.dates=dates_array(root/cfg.dates_file)
        self.ticks=np.load(root/cfg.ticks_file,allow_pickle=True).astype(str)
        self.names=np.load(root/cfg.names_file,allow_pickle=True).astype(str)
        if self.ticks.ndim!=1 or self.names.ndim!=1: raise ValueError('股票和因子轴必须一维')
        t,n,f=len(self.dates),len(self.ticks),len(self.names)
        if len(set(self.names))!=f: raise ValueError('重复因子名')
        self.stock=np.flatnonzero(np.char.str_len(self.ticks)==6)
        if len(set(self.ticks[self.stock]))!=len(self.stock): raise ValueError('重复股票代码')
        self.pv=np.flatnonzero(np.char.startswith(self.names,'tick')|np.char.startswith(self.names,'snap')|np.char.startswith(self.names,'day'))
        self.fund=np.flatnonzero(np.char.startswith(self.names,'fund')|np.char.startswith(self.names,'con'))
        if not len(self.pv) or not len(self.fund): raise ValueError('因子域为空')
        print('excluded factors:',np.delete(self.names,np.r_[self.pv,self.fund]).tolist())
        if cfg.horizon != 1 or cfg.execution_lag != 1 or cfg.lookback<1: raise ValueError('检查 horizon / execution_lag / lookback')
        self.signal=mmap(root/cfg.signal_file,'<f4',(t,f,n))
        self.label=mmap(root/cfg.label_file,'<f8',(t,n))
        self.industry=load_industry(root/cfg.industry_file,(t,n))
        self.universe=None
        if cfg.universe_file:
            self.universe=np.load(root/cfg.universe_file,mmap_mode='r')
            if self.universe.shape!=(t,n) or self.universe.dtype!=np.bool_: raise ValueError('universe 必须为 [T,N] bool')
        self.state=load_state(cfg,self.dates) if use_state else np.zeros((t,0),np.float32)
        self.dims=(len(self.pv)+1,len(self.fund)+1,self.state.shape[1])
        # 只缓存每个日期的有效股票遮罩，不复制整套特征。
        self.stock_mask=np.zeros(n,dtype=bool); self.stock_mask[self.stock]=True

    def load_circ_mv(self):
        """按需读取已对齐的流通市值；不影响基础训练。"""
        if not self.cfg.circ_mv_file:
            return None
        return mmap(Path(self.cfg.root)/self.cfg.circ_mv_file,
                    self.cfg.circ_mv_dtype,(len(self.dates),len(self.ticks)))

    def split(self):
        c=self.cfg; d=self.dates; t=np.arange(c.lookback-1,len(d))
        end=t+c.execution_lag+c.horizon
        # 保守 purge：用于生成标签的最后日期不能跨分割边界。
        valid=end<len(d); t=t[valid]; end=end[valid]
        a,b,e=map(np.datetime64,[c.train_end,c.valid_end,c.test_end])
        train=t[(d[t]<=a)&(d[end]<=a)]
        val=t[(d[t]>a)&(d[t]<=b)&(d[end]<=b)]
        # 测试期可以输出无未来标签的最后几个信号日，评估自动跳过。
        test=np.arange(c.lookback-1,len(d)); test=test[(d[test]>b)&(d[test]<=e)]
        if not all(map(len,[train,val,test])): raise ValueError('至少一个时间分割为空')
        return train,val,test

    def sample(self,t):
        c=self.cfg
        # 从当前日价量因子判断节点有效性，严禁依据未来标签筛选图节点。
        today=np.asarray(self.signal[t,self.pv,:])
        active=self.stock_mask & (np.isfinite(today).any(axis=0) | np.isfinite(self.signal[t,self.fund,:]).any(axis=0))
        if self.universe is not None: active &= self.universe[t]
        ids=np.flatnonzero(active)
        # 先用每日历史可用股票截面标准化，再筛选当前节点；不以未来股票池决定历史归一化。
        l=c.lookback; pv=np.empty((l,len(ids),len(self.pv)+1),np.float32)
        pad=np.empty((l,len(ids)),bool)
        for k,day in enumerate(range(t-l+1,t+1)):
            x=np.asarray(self.signal[day,self.pv,:])[:,self.stock].T
            if self.universe is not None: x[~self.universe[day,self.stock]]=np.nan
            loc=np.searchsorted(self.stock,ids)
            pad[k]=~np.isfinite(x[loc]).any(axis=1)
            pv[k,:,:-1]=normalize(x,c.cross_section_zscore,c.clip)[loc]
            pv[k,:,-1]=np.isfinite(x[loc]).mean(axis=1)
        f=np.asarray(self.signal[t,self.fund,:])[:,self.stock].T
        if self.universe is not None: f[~self.universe[t,self.stock]]=np.nan
        loc=np.searchsorted(self.stock,ids)
        fund_valid=np.isfinite(f[loc]).any(axis=1)
        coverage=np.isfinite(f[loc]).mean(axis=1).astype(np.float32)
        f=np.column_stack((normalize(f,c.cross_section_zscore,c.clip)[loc],coverage))
        target=t+c.execution_lag
        y=np.full(len(ids),np.nan,dtype=np.float32)
        if target+c.horizon<len(self.dates): y[:]=self.label[target,ids]
        return {'x_pv':torch.from_numpy(np.ascontiguousarray(pv.transpose(1,0,2))),
                'padding':torch.from_numpy(np.ascontiguousarray(pad.T)),
                'x_fund':torch.from_numpy(np.ascontiguousarray(f)),
                'fund_valid':torch.from_numpy(fund_valid),
                'industry':torch.from_numpy(self.industry[t,ids].astype(np.int64)),
                'state':torch.from_numpy(self.state[t].copy()),
                'y':torch.from_numpy(y),'ids':torch.from_numpy(ids),'date_idx':int(t)}


class DailyDataset(Dataset):
    def __init__(self,store,indices): self.store=store; self.indices=indices
    def __len__(self): return len(self.indices)
    def __getitem__(self,i): return self.store.sample(int(self.indices[i]))


def build_loaders(store,cfg):
    splits=store.split(); gen=torch.Generator().manual_seed(cfg.seed)
    return [DataLoader(DailyDataset(store,ix),batch_size=None,shuffle=(i==0),num_workers=cfg.workers,
                       pin_memory=torch.cuda.is_available(),generator=gen) for i,ix in enumerate(splits)]
