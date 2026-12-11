"""统一日频面板：NPY映射、截面样本、时间划分。与具体网络无关。"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset



class PanelDataset(Dataset):

    def __init__(self, root, horizon, windows, padding=(), cpu_features=(), prepare_input=None, masks=()):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'metadata.json').read_text(encoding='utf-8'))

        # 模型可声明少量特征在CPU逐日读取，用于模型专属输入组织。
        self.cpu_features, self.prepare_input = tuple(cpu_features), prepare_input

        self.windows, self.padding = dict(windows), tuple(padding)
        if not windows or min(windows.values()) < 1:
            raise ValueError('特征窗口必须为正')
        if len({self.windows[name] for name in self.padding}) > 1:
            raise ValueError('联合 Padding 的窗口长度必须一致')
        
        self.dates, self.ticks, self.stock_ids = (self.load(k) for k in ('dates.npy', 'ticks.npy', 'stock_ids.npy'))
        
        mask_specs = self.meta['masks']
        self.active = self.load(mask_specs['active']['file'])
        # active 是公共股票池；其余 Mask 只按模型声明读取。
        if mask_specs['active']['scope'] != 'stock' or 'active' in masks:
            raise ValueError('active 为公共个股股票池，无需在模型中声明')
        self.masks = {k: self.load(mask_specs[k]['file']) for k in masks}
        self.mask_scopes = {k: mask_specs[k]['scope'] for k in masks}

        info = self.meta['labels'][str(horizon)]
        self.label = self.load(info['file'])
        self.offset = horizon + info['execution_lag']

        self.lookback = max(windows.values())
        specs = {k: self.meta['features'][k] for k in windows}   # windows 本身是一个字典 {'pv':60, 'fund':1, 'industry':1}
        self.features = {k: self.load(v['file']) for k, v in specs.items()}
        self.scopes = {k: v['scope'] for k, v in specs.items()}

        shape = (len(self.dates), len(self.stock_ids))
        if self.label.shape != shape or self.active.shape != shape:
            raise ValueError('Label 或 Active 索引不一致')
        self.feature_shapes = {}
        for name, x in self.features.items():
            axes = shape if self.scopes[name] == 'stock' else shape[:1]
            if x.shape[:len(axes)] != axes:
                raise ValueError(f'{name}: 特征轴不一致')
            self.feature_shapes[name] = x.shape[len(axes):]
        for name, x in self.masks.items():
            axes = shape if self.mask_scopes[name] == 'stock' else shape[:1]
            if x.shape != axes:
                raise ValueError(f'{name}: Mask 轴不一致')
            
        # 标量为1，向量为维数，高维特征保留完整形状供模型构造使用。
        self.dims = {
            name: (shape[0] if len(shape) == 1 else shape or 1)
            for name, shape in self.feature_shapes.items()
        }

    
    def load(self, file):
        return np.load(self.root / file, mmap_mode='r')

    def __len__(self):
        return max(0, len(self.dates) - self.lookback + 1)

    def __getitem__(self, i):
        return self.sample(i + self.lookback - 1)

    def feature(self, k, t, ids):
        """只索引日期与股票轴，保留 dtype 和任意后续特征维度。"""
        l = self.windows[k]
        a = self.features[k][t-l+1:t+1]
        if self.scopes[k] == 'stock':
            a = np.moveaxis(a[:, ids], 0, 1) if l > 1 else a[0, ids]
            a = np.ascontiguousarray(a)
        else:
            a = np.array(a if l > 1 else a[0], copy=True, order='C')
        return torch.from_numpy(a)

    def metadata(self, t):
        """公共股票池、掩码及模型声明的CPU输入；不依赖未来标签。"""
        ids = np.flatnonzero(self.active[t])
        x = {f'{k}_valid': torch.from_numpy(np.array(v[t, ids] if self.mask_scopes[k] == 'stock' else v[t], copy=True))
             for k, v in self.masks.items()}
        if self.padding:
            l = self.windows[self.padding[0]]
            valid = np.logical_or.reduce([self.masks[k][t-l+1:t+1, ids] for k in self.padding])
            x['padding'] = torch.from_numpy(np.ascontiguousarray(~valid.T))
        for k in self.cpu_features:
            x[k] = self.feature(k, t, ids)
        if self.prepare_input is not None:
            x = self.prepare_input(x)
        return ids, {'x': x, 'y': torch.from_numpy(self.label[t, ids]),
                     'ids': torch.from_numpy(self.stock_ids[ids]), 'date_idx': int(t)}

    def sample(self, t):
        ids, batch = self.metadata(t)
        for k in self.windows:
            if k not in self.cpu_features:
                batch['x'][k] = self.feature(k, t, ids)
        return batch

    def split(self, start, valid, test, end):
        """边界为位置索引、左闭右开。训练/验证标签退出日不得跨界。"""
        train = np.arange(max(start, self.lookback-1), valid-self.offset)
        val = np.arange(valid, test-self.offset)
        pred = np.arange(test, end)
        if not (0 <= start < valid < test < end <= len(self.dates)) or not all(map(len, (train, val, pred))):
            raise ValueError('时间窗口不足，检查起止日期、历史窗口与预测期限')
        # 特征筛选只能使用首次训练截止之前的数据。
        for k in self.windows:
            fit_end = self.meta['features'][k].get('fit_end')
            if fit_end and np.datetime64(fit_end) >= self.dates[valid]:
                raise ValueError(f'{k} 的特征筛选使用了训练期之后的数据')
        return train, val, pred

    def boundary(self, date, side='left'):
        return int(self.dates.searchsorted(np.datetime64(date), side=side))
