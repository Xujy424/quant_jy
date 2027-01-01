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
    def __init__(self, dataset, indices, cfg, device, shuffle=False, host_blocks=None):
        self.data, self.indices, self.cfg = dataset, np.asarray(indices), cfg
        self.device, self.shuffle = torch.device(device), shuffle
        self.cuda = self.device.type == 'cuda'
        self.cache = self.cuda and cfg.gpu_cache
        self.rng = np.random.default_rng(cfg.seed)
        self.host_blocks = host_blocks

    def __len__(self):
        return len(self.indices)

    def blocks(self):
        """保留原日期随机顺序；关闭缓存时使用单日块。"""
        if getattr(self.data, 'sequential', False):
            return [np.array([day]) for day in range(int(self.indices[-1])+1)]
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
        if getattr(d, 'sequential', False):
            day = int(days[0])
            return day, {k: self.stage(v) for k,v in d.read_raw(day).items()}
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
        blocks = self.host_blocks if self.host_blocks is not None else prefetch(
            self.blocks(), self._block, self.cfg.prefetch)
        if getattr(d, 'sequential', False):
            targets = set(map(int, self.indices))
            for day, host in blocks:
                x = {k: v.to(self.device, non_blocking=True) for k,v in host.items()}
                x['_reset_stream'] = day == 0
                x['_warmup'] = day not in targets
                x['_make_events'] = day >= max(0, int(self.indices[0])-d.lookback)
                ids = np.flatnonzero(d.active[day,:len(d.ticks)] == 1)
                x['_stock_index'] = torch.from_numpy(ids).to(self.device)
                yield dict(x=x, y=torch.from_numpy(d.raw_label(day)[ids]) if day in targets else torch.empty(0),
                           ids=torch.from_numpy(d.stock_ids[ids]), date_idx=day)
            return
        for days, host, group_host, ids, ptr, stock_index in blocks:
            # 4. 每块一次传输；多日个股数据在设备端转换为 [N,T,...]
            dense = {}
            for name in d.dense:
                start, a = host[name]
                _, scope, window = d.dense[name]
                a = a.to(self.device, non_blocking=True)
                if scope == 'stock' and window > 1:
                    a = a.transpose(0, 1).contiguous()
                dense[name] = (start, a)
            groups = {name: (start, a.to(self.device, non_blocking=True))
                      for name in d.groups for start, a in (group_host[name],)}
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
            del dense, groups, stock_index, host, group_host
            a = nodes = None


class SharedBlocks:
    """One CPU reader, bounded queues holding references to the same host blocks.

    At most one queued block per consumer (zero ahead when prefetch is off).
    Worker failures cancel the producer so a slow/failed consumer cannot deadlock it.
    """
    def __init__(self, reader, count):
        import queue
        import threading
        self.reader = reader
        self.queues = [queue.Queue(maxsize=1) for _ in range(count)]
        self.cancel = threading.Event()
        self.acks = [threading.Event() for _ in range(count)]
        self.end = object()
        self.error = None
        self.read_count = 0
        self.thread = threading.Thread(target=self.produce, daemon=True)

    def put(self, target, value):
        import queue
        while not self.cancel.is_set():
            try:
                target.put(value, timeout=.1)
                return
            except queue.Full:
                pass

    def produce(self):
        import contextlib
        device = torch.cuda.device(self.reader.device) if self.reader.cuda else contextlib.nullcontext()
        try:
            with device:
                for days in self.reader.blocks():
                    if self.cancel.is_set():
                        break
                    block = self.reader._block(days)
                    self.read_count += 1
                    for ack in self.acks:
                        ack.clear()
                    for target in self.queues:
                        self.put(target, block)
                    del block
                    if not self.reader.cfg.prefetch:
                        for ack in self.acks:
                            while not self.cancel.is_set() and not ack.wait(.1):
                                pass
        except BaseException as exc:
            if self.error is None:
                self.error = exc
        finally:
            for target in self.queues:
                self.put(target, self.end)

    def consume(self, index):
        import queue
        while not self.cancel.is_set():
            try:
                value = self.queues[index].get(timeout=.1)
            except queue.Empty:
                continue
            if value is self.end:
                if self.error is not None:
                    raise self.error
                return
            try:
                yield value
            finally:
                del value
                self.acks[index].set()
        if self.error is not None:
            raise self.error

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.cancel.set()
        self.thread.join()
        # Drop queued references even when a worker failed.
        import queue
        for target in self.queues:
            while True:
                try:
                    target.get_nowait()
                except queue.Empty:
                    break
