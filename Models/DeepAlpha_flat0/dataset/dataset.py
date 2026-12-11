"""统一日频面板：NPY映射、截面样本、时间划分。与具体网络无关。"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class PanelDataset(Dataset):
    def __init__(self, root, horizon, windows, padding=(), industry=None):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'metadata.json').read_text(encoding='utf-8'))
        
        self.windows, self.padding, self.graph = dict(windows), tuple(padding), industry
        if not windows or min(windows.values()) < 1:
            raise ValueError('特征窗口必须为正')
        if self.padding and len({windows[k] for k in self.padding}) != 1:
            raise ValueError('联合padding的特征必须具有相同窗口')
        
        self.dates, self.ticks, self.stock_ids = (self.load(k) for k in ('dates.npy', 'ticks.npy', 'stock_ids.npy'))
        self.active = self.load('active.npy')
        info = self.meta['labels'][str(horizon)]
        self.label = self.load(info['file'])
        self.offset = horizon + info['execution_lag']
        self.lookback = max(windows.values())
        self.features = {k: self.load(self.meta['features'][k]['file']) for k in windows}
        self.scopes = {k: self.meta['features'][k]['scope'] for k in windows}
        self.valid = {k: self.load(self.meta['features'][k]['valid']) for k in windows
                      if 'valid' in self.meta['features'][k]}
        industry_file = self.meta.get('auxiliary', {}).get('industry', {}).get('file', 'industry.npy')
        self.industry = self.load(industry_file) if industry else None
        self.dims = {k: x.shape[-1] for k, x in self.features.items()}
        shape = (len(self.dates), len(self.stock_ids))
        if (self.label.shape != shape or self.active.shape != shape or self.label.dtype != np.float32
                or self.active.dtype != bool or np.isnat(self.dates).any() or np.any(self.dates[1:] <= self.dates[:-1])):
            raise ValueError('日期或标签/股票轴不一致')
        for k, x in self.features.items():
            if x.dtype != np.float32 or x.shape[:-1] != (shape if self.scopes[k] == 'stock' else shape[:1]):
                raise ValueError(f'{k}: 特征轴或类型错误')
        if any(v.shape != shape for v in self.valid.values()) or (self.industry is not None and self.industry.shape != shape):
            raise ValueError('辅助矩阵与股票轴不一致')
        if len(self.stock_ids) == 0:
            raise ValueError('股票池为空')

    def load(self, file):
        return np.load(self.root / file, mmap_mode='r')

    def __len__(self):
        return max(0, len(self.dates) - self.lookback + 1)

    def __getitem__(self, i):
        return self.sample(i + self.lookback - 1)

    def metadata(self, t):
        """只用信号日因子覆盖筛选节点，未来标签不参与。"""
        ids = np.flatnonzero(self.active[t])
        x = {}
        for k, valid in self.valid.items():
            x[f'{k}_valid'] = torch.from_numpy(valid[t, ids])
        if self.padding:
            l = self.windows[self.padding[0]]
            valid = np.logical_or.reduce([self.valid[k][t-l+1:t+1, ids] for k in self.padding])
            x['padding'] = torch.from_numpy(np.ascontiguousarray(~valid.T))
        if self.graph:
            ind = self.industry[t, ids]
            eligible = (ind >= 0) & self.valid[self.graph][t, ids]
            x['industry'] = tuple(torch.from_numpy(np.flatnonzero(eligible & (ind == g)))
                                  for g in np.unique(ind[eligible]))
        return ids, {'x': x, 'y': torch.from_numpy(self.label[t, ids]),
                     'ids': torch.from_numpy(self.stock_ids[ids]), 'date_idx': int(t)}

    def sample(self, t):
        ids, batch = self.metadata(t)
        for k, l in self.windows.items():
            a = self.features[k][t-l+1:t+1]
            if self.scopes[k] == 'stock':
                a = a[:, ids].transpose(1, 0, 2) if l > 1 else a[0, ids]
                a = np.ascontiguousarray(a)
            else:
                a = np.array(a if l > 1 else a[0], copy=True, order='C')
            batch['x'][k] = torch.from_numpy(a)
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
