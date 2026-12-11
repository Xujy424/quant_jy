"""单一读取器：CPU逐日路径，CUDA日期块缓存与有界预取。"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch


def prefetch(items, read, enabled):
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


def move(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, tuple):
        return tuple(move(v, device) for v in x)
    return x


def pin(x):
    if isinstance(x, torch.Tensor):
        return x.pin_memory()
    if isinstance(x, tuple):
        return tuple(pin(v) for v in x)
    return x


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
        size = self.cfg.block_size
        blocks = [self.indices[i:i+size] for i in range(0, len(self), size)]
        if self.shuffle:
            blocks = [self.rng.permutation(blocks[i]) for i in self.rng.permutation(len(blocks))]
        return blocks

    def _pin_batch(self, b):
        if self.cuda:
            b['x'] = {k: pin(v) for k, v in b['x'].items()}
            b['y'] = pin(b['y'])
        return b

    def _day(self, t):
        return self._pin_batch(self.data.sample(int(t)))

    def _block(self, days):
        d = self.data
        cache = {}
        for k, l in d.windows.items():
            if k in d.cpu_features:
                continue
            start = int(days.min()) - l + 1
            a = d.features[k][start:int(days.max())+1]
            host = torch.empty(a.shape, dtype=torch.from_numpy(np.empty((), dtype=a.dtype)).dtype, pin_memory=self.cuda)
            np.copyto(host.numpy(), a)
            cache[k] = (start, host)
        samples = []
        for t in days:
            ids, b = d.metadata(int(t))
            samples.append((pin(torch.from_numpy(ids)) if self.cuda else torch.from_numpy(ids),
                            self._pin_batch(b)))
        return cache, samples

    def __iter__(self):
        blocks = self.blocks()
        if not self.cache:
            for b in prefetch((t for block in blocks for t in block), self._day, self.cfg.prefetch):
                b['x'] = {k: move(v, self.device) for k, v in b['x'].items()}
                yield b
            return
        for host, samples in prefetch(blocks, self._block, self.cfg.prefetch):
            cache = {}
            for k, (start, a) in host.items():
                x = move(a, self.device)
                if self.data.scopes[k] == 'stock' and self.data.windows[k] > 1:
                    x = x.transpose(0, 1).contiguous()  # [N,T,F]，块内只转换一次
                cache[k] = (start, x)
            for ids, metadata in samples:
                b = dict(metadata)  # 不把GPU特征写回整块元数据
                ix = move(ids, self.device)
                x = {k: move(v, self.device) for k, v in b['x'].items()}
                for k, (start, a) in cache.items():
                    l, end = self.data.windows[k], b['date_idx'] - start + 1
                    if self.data.scopes[k] == 'stock':
                        x[k] = (a[:, end-l:end].index_select(0, ix).contiguous() if l > 1
                                else a[end-1].index_select(0, ix))
                    else:
                        x[k] = a[end-l:end] if l > 1 else a[end-1]
                b['x'] = x
                yield b
                del x, b
            del cache, host, samples
            a = None  # 释放最后一个块张量引用（全CPU特征时同样安全）
