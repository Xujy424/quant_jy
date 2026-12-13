"""通用日频面板：按窗口读取密集特征、掩码和预计算截面分组。"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PanelDataset(Dataset):
    def __init__(self, root, horizon, windows, masks=None):
        # 1. 数据协议与窗口
        self.root = Path(root)
        self.meta = json.loads((self.root / 'metadata.json').read_text(encoding='utf-8'))
        self.windows, self.mask_windows = dict(windows), dict(masks or {})
        lengths = (*self.windows.values(), *self.mask_windows.values())
        self.lookback = max(lengths)
        if min(lengths) < 1:
            raise ValueError('窗口必须为正')

        # 2. 公共索引、股票池与标签
        self.dates, self.ticks, self.stock_ids = map(self.load, ('dates.npy', 'ticks.npy', 'stock_ids.npy'))
        mask_specs = self.meta['masks']
        label_spec = self.meta['labels'][str(horizon)]
        self.active, self.label = self.load(mask_specs['active']['file']), self.load(label_spec['file'])
        self.offset = horizon + label_spec['execution_lag']

        # 3. 密集特征与预计算分组
        self.features, self.groups, self.scopes, self.dims = {}, {}, {}, {}
        for name, window in self.windows.items():
            spec = self.meta['features'][name]
            if spec.get('layout') == 'groups':
                if window != 1:
                    raise ValueError(f'{name}: 分组仅支持单日读取')
                self.groups[name] = tuple(self.load(f"{spec['file']}_{part}.npy")
                                          for part in ('indices', 'group_ptr', 'day_ptr'))
            else:
                x, scope = self.load(spec['file']), spec['scope']
                self.features[name], self.scopes[name] = x, scope
                s = x.shape[2:] if scope == 'stock' else x.shape[1:]
                self.dims[name] = s[0] if len(s) == 1 else s or 1

        # 4. 特征和掩码使用同一份密集数据读取协议（数组引用，不复制数据）
        self.masks = {name: self.load(mask_specs[name]['file']) for name in self.mask_windows}
        self.mask_scopes = {name: mask_specs[name]['scope'] for name in self.mask_windows}
        self.dense = {name: (x, self.scopes[name], self.windows[name])
                      for name, x in self.features.items()}
        self.dense.update({f'{name}_valid': (x, self.mask_scopes[name], self.mask_windows[name])
                           for name, x in self.masks.items()})

    def load(self, file):
        return np.load(self.root / file, mmap_mode='r')

    def __len__(self):
        return max(0, len(self.dates) - self.lookback + 1)

    def __getitem__(self, i):
        return self.sample(i + self.lookback - 1)

    @staticmethod
    def read_window(x, scope, window, t, ids):
        """普通 CPU 取数：单日省略时间轴，个股多日数据为 [N,L,...]。"""
        a = x[t] if window == 1 else x[t-window+1:t+1]
        if scope == 'stock':
            a = a[ids] if window == 1 else a[:, ids].swapaxes(0, 1)
            return torch.from_numpy(np.ascontiguousarray(a))
        return torch.from_numpy(np.array(a, copy=True, order='C'))

    @staticmethod
    def group_slices(group_ptr, day_ptr, t, base=0):
        """分组边界保留为 CPU 整数，避免 GPU 标量同步。"""
        return (slice(int(group_ptr[i])-base, int(group_ptr[i+1])-base)
                for i in range(day_ptr[t], day_ptr[t+1]))

    def read_groups(self, name, t):
        indices, group_ptr, day_ptr = self.groups[name]
        return tuple(torch.from_numpy(indices[s].copy())
                     for s in self.group_slices(group_ptr, day_ptr, t))

    def sample(self, t):
        """标准 Dataset 单日读取接口，用于直接索引与测试。"""
        ids = np.flatnonzero(self.active[t])
        x = {name: self.read_window(a, scope, window, t, ids)
             for name, (a, scope, window) in self.dense.items()}
        x.update({name: self.read_groups(name, t) for name in self.groups})
        return dict(x=x, y=torch.from_numpy(self.label[t, ids]),
                    ids=torch.from_numpy(self.stock_ids[ids]), date_idx=int(t))

    def split(self, start, valid, test, end):
        """剔除跨越训练/验证边界的标签，防止未来信息泄漏。"""
        train = np.arange(max(start, self.lookback-1), valid-self.offset)
        val, pred = np.arange(valid, test-self.offset), np.arange(test, end)
        if not (0 <= start < valid < test < end <= len(self.dates)) or not all(map(len, (train, val, pred))):
            raise ValueError('时间窗口不足或边界错误')
        for domain, names in (('features', self.windows), ('masks', self.mask_windows)):
            for name in names:
                fit_end = self.meta[domain][name].get('fit_end')
                if fit_end and np.datetime64(fit_end) >= self.dates[valid]:
                    raise ValueError(f'{name} 的筛选使用了训练期之后的数据')
        return train, val, pred

    def boundary(self, date, side='left'):
        return int(self.dates.searchsorted(np.datetime64(date), side=side))
