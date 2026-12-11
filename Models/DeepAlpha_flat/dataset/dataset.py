"""通用日频面板：读取密集特征、掩码和已整理的截面分组。"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class PanelDataset(Dataset):
    def __init__(self, root, horizon, windows, masks=None):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'metadata.json').read_text(encoding='utf-8'))
        self.windows, self.mask_windows = dict(windows), dict(masks or {})
        self.lookback = max((*self.windows.values(), *self.mask_windows.values()))
        if min((*self.windows.values(), *self.mask_windows.values())) < 1:
            raise ValueError('窗口必须为正')
        self.dates, self.ticks, self.stock_ids = (self.load(name) for name in ('dates.npy', 'ticks.npy', 'stock_ids.npy'))
        mask_specs = self.meta['masks']
        self.active = self.load(mask_specs['active']['file'])
        info = self.meta['labels'][str(horizon)]
        self.label, self.offset = self.load(info['file']), horizon + info['execution_lag']
        shape = (len(self.dates), len(self.stock_ids))
        if self.label.shape != shape or self.active.shape != shape or self.active.dtype != bool:
            raise ValueError('Label 或 Active 索引不一致')

        specs = {name: self.meta['features'][name] for name in windows}
        self.features, self.groups, self.scopes, self.feature_shapes = {}, {}, {}, {}
        for name, spec in specs.items():
            layout, scope = spec.get('layout', 'dense'), spec['scope']
            if layout == 'groups':
                if scope != 'cross_section' or windows[name] != 1:
                    raise ValueError(f'{name}: 截面分组仅支持单日读取')
                self.groups[name] = tuple(self.load(f"{spec['file']}_{part}.npy")
                                          for part in ('indices', 'group_ptr', 'day_ptr'))
                if len(self.groups[name][2]) != shape[0] + 1:
                    raise ValueError(f'{name}: 分组日期轴不一致')
                continue
            if layout != 'dense' or scope not in ('stock', 'market'):
                raise ValueError(f'{name}: 未知 layout 或 scope')
            x = self.load(spec['file'])
            axes = shape if scope == 'stock' else shape[:1]
            if x.shape[:len(axes)] != axes:
                raise ValueError(f'{name}: 特征轴不一致')
            self.features[name], self.scopes[name] = x, scope
            self.feature_shapes[name] = x.shape[len(axes):]
        self.dims = {name: (s[0] if len(s) == 1 else s or 1)
                     for name, s in self.feature_shapes.items()}
        self.masks = {name: self.load(mask_specs[name]['file']) for name in self.mask_windows}
        self.mask_scopes = {name: mask_specs[name]['scope'] for name in self.mask_windows}
        for name, x in self.masks.items():
            scope = self.mask_scopes[name]
            if scope not in ('stock', 'market') or x.shape != (shape if scope == 'stock' else shape[:1]) or x.dtype != bool:
                raise ValueError(f'{name}: Mask 轴或类型不一致')

    def load(self, file):
        return np.load(self.root / file, mmap_mode='r')

    def __len__(self):
        return max(0, len(self.dates) - self.lookback + 1)

    def __getitem__(self, i):
        return self.sample(i + self.lookback - 1)

    @staticmethod
    def read_window(x, scope, window, t, ids):
        """Feature 和 Mask 共用索引规则，保留 dtype 及任意尾部维度。"""
        a = x[t-window+1:t+1]
        if scope == 'stock':
            a = np.moveaxis(a[:, ids], 0, 1) if window > 1 else a[0, ids]
            a = np.ascontiguousarray(a)
        else:
            a = np.array(a if window > 1 else a[0], copy=True, order='C')
        return torch.from_numpy(a)

    def feature(self, name, t, ids):
        return self.read_window(self.features[name], self.scopes[name], self.windows[name], t, ids)

    def read_groups(self, name, t):
        """仅按偏移量切片；不重新排序、分组或匹配股票。"""
        indices, group_ptr, day_ptr = self.groups[name]
        return tuple(torch.from_numpy(indices[group_ptr[i]:group_ptr[i+1]].copy())
                     for i in range(day_ptr[t], day_ptr[t+1]))

    def sample_info(self, t):
        """每日截面索引、掩码、预计算分组与标签；不读取大规模密集特征。"""
        ids = np.flatnonzero(self.active[t])
        x = {f'{name}_valid': self.read_window(mask, self.mask_scopes[name], self.mask_windows[name], t, ids)
             for name, mask in self.masks.items()}
        x.update({name: self.read_groups(name, t) for name in self.groups})
        return ids, {'x': x, 'y': torch.from_numpy(self.label[t, ids]),
                     'ids': torch.from_numpy(self.stock_ids[ids]), 'date_idx': int(t)}

    def sample(self, t):
        ids, batch = self.sample_info(t)
        batch['x'].update({name: self.feature(name, t, ids) for name in self.features})
        return batch

    def split(self, start, valid, test, end):
        """训练/验证标签退出日不得跨界。"""
        train = np.arange(max(start, self.lookback-1), valid-self.offset)
        val = np.arange(valid, test-self.offset)
        pred = np.arange(test, end)
        if not (0 <= start < valid < test < end <= len(self.dates)) or not all(map(len, (train, val, pred))):
            raise ValueError('时间窗口不足，检查起止日期、历史窗口与预测期限')
        for specs, names in ((self.meta['features'], self.windows), (self.meta['masks'], self.mask_windows)):
            for name in names:
                fit_end = specs[name].get('fit_end')
                if fit_end and np.datetime64(fit_end) >= self.dates[valid]:
                    raise ValueError(f'{name} 的筛选使用了训练期之后的数据')
        return train, val, pred

    def boundary(self, date, side='left'):
        return int(self.dates.searchsorted(np.datetime64(date), side=side))
