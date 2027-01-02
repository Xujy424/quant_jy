"""按日期准备 CPU 数据块，传入设备后生成每日 batch。"""
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch


def prefetch(items, read, enabled):
    # 单模型读取时，使用一个 CPU 线程提前准备下一块。
    if not enabled:
        yield from map(read, items)
        return
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = None
        for item in items:
            following = executor.submit(read, item)
            if future is not None:
                yield future.result()
            future = following
        if future is not None:
            yield future.result()


class PanelLoader:
    def __init__(self, dataset, indices, cfg, device, shuffle=False, host_blocks=None):
        self.data, self.indices, self.cfg = dataset, np.asarray(indices), cfg
        self.device = torch.device(device)
        self.cuda = self.device.type == 'cuda'
        self.cache = self.cuda and cfg.gpu_cache
        self.shuffle = shuffle
        self.rng = np.random.default_rng(cfg.seed)
        self.host_blocks = host_blocks

    def __len__(self):
        # 长度只统计目标日期，历史预热单独计数。
        return len(self.indices)

    def blocks(self):
        # 1. 确定日期顺序：递推模型逐日重放历史，普通面板支持训练日期随机化。
        if getattr(self.data, 'sequential', False):
            return (np.array([day]) for day in range(int(self.indices[-1])+1))
        size = self.cfg.block_size
        blocks = [self.indices[start:start+size] for start in range(0, len(self), size)]
        if self.shuffle:
            blocks = [self.rng.permutation(blocks[i]) for i in self.rng.permutation(len(blocks))]
        # 关闭 GPU 多日缓存时，将日期块拆成单日传输。
        return blocks if self.cache else (days[i:i+1] for days in blocks for i in range(len(days)))

    def stage(self, array):
        # 2. 当日视图或 mmap 切片只复制一次；CUDA 读取使用锁页内存。
        dtype = torch.from_numpy(np.empty(0, dtype=array.dtype)).dtype
        host = torch.empty(array.shape, dtype=dtype, pin_memory=self.cuda)
        np.copyto(host.numpy(), array)
        return host

    def _block(self, days):
        # 3. CPU 准备原始字段，或包含历史窗口的 prepared 数据块。
        data = self.data
        if getattr(data, 'sequential', False):
            day = int(days[0])
            raw = {name: self.stage(value) for name, value in data.read_raw(day).items()}
            return dict(day=day, raw=raw)

        first, last = int(days.min()), int(days.max())
        dense = {name: (first-window+1, self.stage(array[first-window+1:last+1]))
                 for name, (array, scope, window) in data.dense.items()}
        groups = {}
        # group_ptr 定位组内节点，day_ptr 定位当天有哪些组。
        for name, (nodes, group_ptr, day_ptr) in data.groups.items():
            start, end = int(group_ptr[day_ptr[first]]), int(group_ptr[day_ptr[last+1]])
            groups[name] = (start, self.stage(nodes[start:end]))
        ids = [np.flatnonzero(data.active[day]) for day in days]
        ptr = np.r_[0, np.cumsum([len(rows) for rows in ids])]
        return dict(days=days, dense=dense, groups=groups, ids=ids, ptr=ptr,
                    stock_index=self.stage(np.concatenate(ids)))

    def __iter__(self):
        # 4. 共用同一个 batch 协议：x 在设备上，y 和股票编号在 CPU 上。
        blocks = self.host_blocks if self.host_blocks is not None else prefetch(
            self.blocks(), self._block, self.cfg.prefetch)
        if getattr(self.data, 'sequential', False):
            yield from self._raw_batches(blocks)
        else:
            yield from self._panel_batches(blocks)

    def _raw_batches(self, blocks):
        # 5a. localdata：保留全股票原始状态，只将可交易股票索引交给模型筛选。
        data = self.data
        targets = set(map(int, self.indices))
        event_start = max(0, int(self.indices[0])-data.lookback)
        for block in blocks:
            day = block['day']
            x = {name: value.to(self.device, non_blocking=True) for name, value in block['raw'].items()}
            ids = np.flatnonzero(data.active[day,:len(data.ticks)] == 1)
            x.update(_reset_stream=day == 0, _warmup=day not in targets, _make_events=day >= event_start,
                     _stock_index=torch.from_numpy(ids).to(self.device))
            # 日频 [N]、分钟频 [241,N] 分别传递，分钟轴由 FeatureStream 处理。
            label = torch.from_numpy(data.raw_label(day)[ids]) if day in targets else torch.empty(0)
            yield dict(x=x, y=label, ids=torch.from_numpy(data.stock_ids[ids]), date_idx=day)
            del x, block

    def _panel_batches(self, blocks):
        # 5b. prepared：每块传输一次，窗口切片和股票筛选都在设备内完成。
        data = self.data
        for block in blocks:
            dense = {}
            for name, (_, scope, window) in data.dense.items():
                start, array = block['dense'][name]
                array = array.to(self.device, non_blocking=True)
                if scope == 'stock' and window > 1:
                    array = array.transpose(0, 1).contiguous()
                dense[name] = (start, array)
            groups = {}
            for name in data.groups:
                start, nodes = block['groups'][name]
                groups[name] = (start, nodes.to(self.device, non_blocking=True))
            stock_index = block['stock_index'].to(self.device, non_blocking=True)
            for j, day in enumerate(block['days']):
                day = int(day)
                rows = stock_index[block['ptr'][j]:block['ptr'][j+1]]
                x = {}
                for name, (start, array) in dense.items():
                    _, scope, window = data.dense[name]
                    end = day-start+1
                    if scope == 'stock':
                        value = array[:, end-window:end] if window > 1 else array[end-1]
                        x[name] = value.index_select(0, rows).contiguous()
                    else:
                        x[name] = array[end-window:end] if window > 1 else array[end-1]
                for name, (base, nodes) in groups.items():
                    _, group_ptr, day_ptr = data.groups[name]
                    x[name] = tuple(nodes[group_ptr[i]-base:group_ptr[i+1]-base]
                                    for i in range(day_ptr[day],day_ptr[day+1]))
                ids = block['ids'][j]
                yield dict(x=x, y=torch.from_numpy(data.label[day, ids]),
                           ids=torch.from_numpy(data.stock_ids[ids]), date_idx=day)
                del x, rows
            # 进入下一块前释放当前块引用，避免临时变量保留上一块设备数据。
            del dense, groups, stock_index, block
            array = nodes = value = None


class SharedBlocks:
    # 多模型只读取一份 CPU 数据；每个消费者队列容量为 1。
    # 关闭预取时，生产者等待所有消费者释放当前块后再读取下一块。
    def __init__(self, reader, count):
        self.reader = reader
        self.queues = [queue.Queue(maxsize=1) for _ in range(count)]
        self.cancel = threading.Event()
        self.acks = [threading.Event() for _ in range(count)]
        self.end = object()
        self.error = None
        self.read_count = 0
        self.thread = threading.Thread(target=self.produce, daemon=True)

    def put(self, target, value):
        # 有界等待保证任务失败后能够响应取消，不会一直卡在满队列上。
        while not self.cancel.is_set():
            try:
                target.put(value, timeout=.1)
                return
            except queue.Full:
                continue

    def produce(self):
        # 1. 读取一块，将同一份 CPU 张量引用分发给各模型。
        scope = torch.cuda.device(self.reader.device) if self.reader.cuda else nullcontext()
        try:
            with scope:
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
        except BaseException as error:
            self.error = self.error or error
        finally:
            for target in self.queues:
                self.put(target, self.end)

    def consume(self, index):
        # 2. 消费者逐块取数；处理完当前块后通知生产者。
        while not self.cancel.is_set():
            try:
                block = self.queues[index].get(timeout=.1)
            except queue.Empty:
                continue
            if block is self.end:
                break
            try:
                yield block
            finally:
                del block
                self.acks[index].set()
        if self.error is not None:
            raise self.error

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        # 3. 无论正常结束还是异常退出，都停止生产并释放队列中的数据引用。
        self.cancel.set()
        self.thread.join()
        for target in self.queues:
            while True:
                try:
                    target.get_nowait()
                except queue.Empty:
                    break
