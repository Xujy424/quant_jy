"""按交易日训练；CUDA 按连续日期块缓存 FP32 特征，CPU 路径兼容旧版。"""
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import os
import numpy as np
import torch
from torch.utils.data import Dataset


def _metadata(p, t):
    """当天节点及历史有效性；标签不参与节点选择。"""
    l = p.cfg.lookback
    ids = np.flatnonzero(p.active[t])
    padding = np.ascontiguousarray(~p.pv_valid[t-l+1:t+1, ids].T)
    fund_valid = p.fund_valid[t, ids]
    industry = p.industry[t, ids]
    eligible = (industry >= 0) & fund_valid
    groups = tuple(torch.from_numpy(np.flatnonzero(eligible & (industry == g)))
                   for g in np.unique(industry[eligible]))
    batch = {'padding': torch.from_numpy(padding),
             'fund_valid': torch.from_numpy(fund_valid), 'industry': groups,
             'state': torch.from_numpy(p.state[t].copy()),
             'y': torch.from_numpy(p.label[t, ids]),
             'ids': torch.from_numpy(p.stock_ids[ids]), 'date_idx': t}
    return ids, batch


def _pin(batch):
    for k in ('x_pv', 'x_fund', 'padding', 'fund_valid', 'state', 'y'):
        if k in batch:
            batch[k] = batch[k].pin_memory()
    batch['industry'] = tuple(ix.pin_memory() for ix in batch['industry'])
    return batch


def _prefetch(items, read, enabled):
    """单线程、有界预取：只保留当前和下一块，异常向主线程传递。"""
    items = iter(items)
    if not enabled:
        yield from map(read, items)
        return
    first = next(items, None)
    if first is None:
        return
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(read, first)
        for item in items:
            current = future.result()
            future = executor.submit(read, item)
            yield current
            del current
        yield future.result()


class DailyDataset(Dataset):
    """旧版逐日读取路径，保留用于 CPU 及性能对照。"""
    def __init__(self, pool, indices):
        self.pool = pool
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        p = self.pool
        t = int(self.indices[i]); l = p.cfg.lookback
        ids, b = _metadata(p, t)
        x = np.empty((len(ids), l, p.dims[0]), dtype=np.float32)
        for k, day in enumerate(range(t-l+1, t+1)):
            x[:, k, :] = p.pv[day, ids]
        b['x_pv'] = torch.from_numpy(x)
        b['x_fund'] = torch.from_numpy(p.fund[t, ids])
        return b


class DailyLoader:
    """每日完整截面；块间、块内随机顺序与旧版完全一致。"""
    def __init__(self, dataset, shuffle, cfg, pin=False):
        self.dataset, self.shuffle, self.cfg, self.pin = dataset, shuffle, cfg, pin
        self.rng = np.random.default_rng(cfg.seed)

    def __len__(self):
        return len(self.dataset)

    def _order(self):
        order = np.arange(len(self))
        if not self.shuffle:
            return order
        size = max(1, self.cfg.shuffle_block)
        blocks = [self.rng.permutation(order[i:i+size]) for i in range(0, len(order), size)]
        return np.concatenate([blocks[i] for i in self.rng.permutation(len(blocks))])

    def _read(self, i):
        b = self.dataset[int(i)]
        return _pin(b) if self.pin else b

    def __iter__(self):
        yield from _prefetch(self._order(), self._read, self.cfg.prefetch)


class BlockLoader(DailyLoader):
    """每块传输 L+B-1 日价量数据；在 GPU 内按当天节点构造窗口。"""
    def __init__(self, dataset, shuffle, cfg, device):
        self.device = torch.device(device)
        super().__init__(dataset, shuffle, cfg, pin=self.device.type == 'cuda')

    def _blocks(self):
        size = max(1, self.cfg.shuffle_block)
        # 不重新随机；沿用旧版日期排列，仅恢复对应的连续日期块。
        for _, indices in groupby(self._order(), key=lambda i: int(i)//size):
            yield self.dataset.indices[list(indices)]

    def _host(self, a):
        # 直接从 mmap 拷入 pinned buffer，避免先生成普通大数组再 pin。
        x = torch.empty(a.shape, dtype=torch.float32, pin_memory=self.pin)
        np.copyto(x.numpy(), a)
        return x

    def _read_block(self, days):
        p = self.dataset.pool
        first, last = int(days.min()), int(days.max())
        start = first - p.cfg.lookback + 1
        pv = self._host(p.pv[start:last+1])
        fund = self._host(p.fund[first:last+1])
        samples = []
        for day in days:
            ids, b = _metadata(p, int(day))
            ids = torch.from_numpy(ids)
            if self.pin:
                ids = ids.pin_memory()
                b = _pin(b)
            samples.append((ids, b))
        return start, first, pv, fund, samples

    def __iter__(self):
        l = self.dataset.pool.cfg.lookback
        for start, first, host_pv, host_fund, samples in _prefetch(
                self._blocks(), self._read_block, self.cfg.prefetch):
            # 每块仅传输一次；转为 [N,T,F] 后在 GPU 内 gather 股票历史。
            pv = host_pv.to(self.device, non_blocking=self.pin).transpose(0, 1).contiguous()
            fund = host_fund.to(self.device, non_blocking=self.pin)
            for ids, metadata in samples:
                b = dict(metadata)  # samples 仅保留小型 CPU 元数据
                ix = ids.to(self.device, non_blocking=self.pin)
                t = b['date_idx']; end = t-start+1
                b['x_pv'] = pv[:, end-l:end, :].index_select(0, ix).contiguous()
                b['x_fund'] = fund[t-first].index_select(0, ix)
                yield b
                del b
            del pv, fund, host_pv, host_fund, samples


def build_loaders(pool, cfg, device):
    device = torch.device(device)
    block = device.type == 'cuda' and os.getenv('DEEPALPHA_GPU_CACHE', '1') != '0'
    print(f'data loader: {"GPU block cache (FP32)" if block else "daily CPU"}; '
          f'shuffle_block={cfg.shuffle_block}, prefetch={cfg.prefetch}', flush=True)
    return [BlockLoader(DailyDataset(pool, ix), i == 0, cfg, device) if block
            else DailyLoader(DailyDataset(pool, ix), i == 0, cfg, pin=device.type == 'cuda')
            for i, ix in enumerate(pool.split())]
