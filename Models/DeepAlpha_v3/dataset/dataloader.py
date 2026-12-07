"""每日完整截面；连续磁盘布局、局部随机、单线程有界预取。"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.utils.data import Dataset


class DailyDataset(Dataset):
    def __init__(self, pool, indices):
        self.pool = pool
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        p = self.pool
        t = int(self.indices[i]); l = p.cfg.lookback
        ids = np.flatnonzero(p.active[t])  # 不使用未来标签选节点
        x = np.empty((len(ids),l,p.dims[0]), dtype=np.float32)
        # 已准备的数据为 [T,N,F]，只拷贝当天图节点所需历史。
        for k,day in enumerate(range(t-l+1,t+1)):
            x[:,k,:] = p.pv[day,ids]
        padding = np.ascontiguousarray(~p.pv_valid[t-l+1:t+1,ids].T)
        fund_valid = p.fund_valid[t,ids]
        industry = p.industry[t,ids]
        # 在 CPU 生成行业分组，避免每层在 GPU 上 unique/nonzero 同步。
        eligible = (industry>=0)&fund_valid
        groups = tuple(torch.from_numpy(np.flatnonzero(eligible & (industry==g)))
                       for g in np.unique(industry[eligible]))
        y = p.label[t,ids]
        return {'x_pv':torch.from_numpy(x),
                'x_fund':torch.from_numpy(p.fund[t,ids]),
                'padding':torch.from_numpy(padding),
                'fund_valid':torch.from_numpy(fund_valid),
                'industry':groups,
                'state':torch.from_numpy(p.state[t].copy()),
                'y':torch.from_numpy(y),
                'ids':torch.from_numpy(p.stock_ids[ids]), 'date_idx':t}


class DailyLoader:
    """一个样本即一天；不跨日堆叠，不依赖 /dev/shm 或多进程 mmap。"""
    def __init__(self,dataset,shuffle,cfg,pin=False):
        self.dataset,self.shuffle,self.cfg,self.pin = dataset,shuffle,cfg,pin
        self.rng = np.random.default_rng(cfg.seed)

    def __len__(self):
        return len(self.dataset)

    def _order(self):
        order = np.arange(len(self))
        if not self.shuffle:
            return order
        size = max(1,self.cfg.shuffle_block)
        blocks = [self.rng.permutation(order[i:i+size]) for i in range(0,len(order),size)]
        return np.concatenate([blocks[i] for i in self.rng.permutation(len(blocks))])

    def _read(self,i):
        b = self.dataset[int(i)]
        if self.pin:
            for k in ('x_pv','x_fund','padding','fund_valid','state','y'):
                b[k] = b[k].pin_memory()
            b['industry'] = tuple(ix.pin_memory() for ix in b['industry'])
        return b

    def __iter__(self):
        order = iter(self._order())
        if not self.cfg.prefetch:
            yield from map(self._read,order)
            return
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self._read,next(order))
            for i in order:
                b = future.result()
                future = executor.submit(self._read,i)
                yield b
            yield future.result()


def build_loaders(pool,cfg,device):
    return [DailyLoader(DailyDataset(pool,ix),i==0,cfg,pin=device.type=='cuda')
            for i,ix in enumerate(pool.split())]
