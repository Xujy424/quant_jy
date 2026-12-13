"""日频面板数据管理：mmap、数据协议与时间划分。"""
import json
from pathlib import Path

import numpy as np


class PanelDataset:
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
        self.dense, self.groups, self.dims = {}, {}, {}
        for name, window in self.windows.items():
            spec = self.meta['features'][name]
            if spec.get('layout') == 'groups':
                if window != 1:
                    raise ValueError(f'{name}: 分组仅支持单日读取')
                self.groups[name] = tuple(self.load(f"{spec['file']}_{part}.npy")
                                          for part in ('indices', 'group_ptr', 'day_ptr'))
            else:
                x, scope = self.load(spec['file']), spec['scope']
                self.dense[name] = (x, scope, window)
                s = x.shape[2:] if scope == 'stock' else x.shape[1:]
                self.dims[name] = s[0] if len(s) == 1 else s or 1

        # 4. 掩码与特征共享密集数据协议
        for name, window in self.mask_windows.items():
            spec = mask_specs[name]
            self.dense[f'{name}_valid'] = (self.load(spec['file']), spec['scope'], window)

    def load(self, file):
        return np.load(self.root / file, mmap_mode='r')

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
