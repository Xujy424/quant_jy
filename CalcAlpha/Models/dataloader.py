"""统一日期块读取：密集特征、掩码和分组节点一次传输，设备内逐日切片。"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch


def prefetch(items, read, enabled):
    """CPU 提前准备下一块，保留原单线程预取。"""
    if not enabled:
        yield from map(read, items)
        return
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = None
        for item in items:
            nxt = executor.submit(read, item)
            if future is not None:
                yield future.result()
            future = nxt
        if future is not None:
            yield future.result()


class PanelLoader:
    def __init__(self, dataset, indices, cfg, device, shuffle=False):
        self.data, self.indices, self.cfg = dataset, np.asarray(indices), cfg
        self.device, self.shuffle = torch.device(device), shuffle
        self.cuda = self.device.type == 'cuda'
        self.cache = self.cuda and cfg.gpu_cache
        self.rng = np.random.default_rng(cfg.seed)

    def __len__(self):
        return len(self.indices)

    def blocks(self):
        """保留原日期随机顺序；关闭缓存时使用单日块。"""
        size = self.cfg.block_size
        blocks = [self.indices[i:i+size] for i in range(0, len(self), size)]
        if self.shuffle:
            blocks = [self.rng.permutation(blocks[i]) for i in self.rng.permutation(len(blocks))]
        return blocks if self.cache else (b[i:i+1] for b in blocks for i in range(len(b)))

    def stage(self, a):
        """将 mmap 切片复制至连续 CPU Tensor；CUDA 模式使用锁页内存。"""
        host = torch.empty(a.shape, dtype=torch.from_numpy(np.empty((), dtype=a.dtype)).dtype,
                           pin_memory=self.cuda)
        np.copyto(host.numpy(), a)
        return host

    def _block(self, days):
        # 1. 特征与 Mask 统一读取连续日期块
        d = self.data
        first, last = int(days.min()), int(days.max())
        dense = {name: (first-window+1, self.stage(a[first-window+1:last+1]))
                 for name, (a, scope, window) in d.dense.items()}

        # 2. 只读取本块分组节点，边界仍使用原始 CPU 指针
        groups = {}
        for name, (nodes, gp, dp) in d.groups.items():
            start, end = int(gp[dp[first]]), int(gp[dp[last+1]])
            groups[name] = (start, self.stage(nodes[start:end]))

        # 3. 打包当日股票索引；标签保持 CPU，兼容现有 loss/predict
        ids = [np.flatnonzero(d.active[t]) for t in days]
        ptr = np.r_[0, np.cumsum([len(i) for i in ids])]
        stock_index = self.stage(np.concatenate(ids))
        return days, dense, groups, ids, ptr, stock_index

    def __iter__(self):
        d = self.data
        for days, host, group_host, ids, ptr, stock_index in prefetch(
                self.blocks(), self._block, self.cfg.prefetch):
            # 4. 每块一次传输；多日个股数据在设备端转换为 [N,T,...]
            dense = {}
            for name, (start, a) in host.items():
                _, scope, window = d.dense[name]
                a = a.to(self.device, non_blocking=True)
                if scope == 'stock' and window > 1:
                    a = a.transpose(0, 1).contiguous()
                dense[name] = (start, a)
            groups = {name: (start, a.to(self.device, non_blocking=True))
                      for name, (start, a) in group_host.items()}
            stock_index = stock_index.to(self.device, non_blocking=True)
            a = None

            # 5. 每日只做设备内切片、索引；不重复传输 Mask 或行业节点
            for j, t in enumerate(days):
                t = int(t)
                ix = stock_index[ptr[j]:ptr[j+1]]
                x = {}
                for name, (start, a) in dense.items():
                    _, scope, window = d.dense[name]
                    end = t-start+1
                    if scope == 'stock':
                        x[name] = (a[:, end-window:end].index_select(0, ix).contiguous()
                                   if window > 1 else a[end-1].index_select(0, ix))
                    else:
                        x[name] = a[end-window:end] if window > 1 else a[end-1]
                for name, (base, nodes) in groups.items():
                    _, gp, dp = d.groups[name]
                    x[name] = tuple(nodes[gp[i]-base:gp[i+1]-base]
                                    for i in range(dp[t], dp[t+1]))
                yield dict(x=x, y=torch.from_numpy(d.label[t, ids[j]]),
                           ids=torch.from_numpy(d.stock_ids[ids[j]]), date_idx=t)
                del x, ix
            # 释放设备块；下一块仍由 CPU 线程预取
            del dense, groups, stock_index
            a = nodes = None
