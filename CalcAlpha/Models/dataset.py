"""日频面板数据管理：mmap、数据协议与时间划分。"""
import json
from pathlib import Path

import numpy as np


class FactorView:
    """按日期块惰性选取因子列，兼容原Loader的数组切片接口。"""
    def __init__(self, array, columns):
        self.array, self.columns = array, columns
        self.shape = (*array.shape[:-1], len(columns))
        self.dtype = array.dtype

    def __getitem__(self, index):
        return np.take(self.array[index], self.columns, axis=-1)


class PanelDataset:
    def __init__(self, root, horizon, windows, masks=None, label_variant="zscore"):
        if hasattr(root, "dense") and hasattr(root, "label"):
            # In-memory datasets can implement the same panel contract without
            # creating an on-disk metadata or feature directory.
            self.__dict__.update(root.__dict__)
            return
        # 1. 数据协议与窗口
        path = Path(root)
        metadata_path = path if path.is_file() else path / 'metadata.json'
        raw_meta = json.loads(metadata_path.read_text(encoding='utf-8'))
        if raw_meta.get('source') == 'localdata':
            self._init_localdata(raw_meta, horizon, windows, masks, label_variant)
            return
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
        label_file = Path(label_spec['file'])
        if label_variant != 'zscore':
            label_file = label_file.with_name(f'{label_file.stem}_{label_variant}.npy')
        if not (self.root / label_file).exists():
            raise FileNotFoundError(f'标签不存在: {self.root / label_file}，请先运行 CalcAlpha/Models/data/prepare_labels.py')
        self.active, self.label = self.load(mask_specs['active']['file']), self.load(label_file)
        self.horizon = horizon

        # 3. 密集特征与预计算分组
        self.dense, self.groups, self.dims = {}, {}, {}
        self.factor_coverage, self.original_dense = {}, {}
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
                if spec.get('factor_coverage'):
                    self.original_dense[name] = (x, scope, window)
                    self.factor_coverage[name] = self.load(spec['factor_coverage'])
                s = x.shape[2:] if scope == 'stock' else x.shape[1:]
                self.dims[name] = s[0] if len(s) == 1 else s or 1

        # 4. 掩码与特征共享密集数据协议
        for name, window in self.mask_windows.items():
            spec = mask_specs[name]
            self.dense[f'{name}_valid'] = (self.load(spec['file']), spec['scope'], window)

    def _init_localdata(self, meta, horizon, windows, masks, label_variant):
        from GetData import DataPool
        if label_variant != 'zscore':
            raise ValueError('localdata labels currently support zscore')
        self.meta, self.horizon = meta, horizon
        self.pool = DataPool(meta['root']) if meta.get('root') else DataPool()
        self.dates, self.ticks = self.pool.axis.trade_dates, self.pool.axis.ticks
        self.stock_ids = np.arange(len(self.ticks))
        self.windows, self.mask_windows = dict(windows), dict(masks or {})
        self.lookback = meta['lookback']
        self.sequential = True
        self.raw = {k: self.pool.load(v['field']) for k,v in meta['features'].items()}
        self.active = self.pool.load(meta['active_field'])
        self.dense, self.groups, self.dims = {}, {}, {}
        self.factor_coverage, self.original_dense = {}, {}

    def read_raw(self, day):
        return {name: np.array(array[day, ..., :len(self.ticks)], dtype=np.float32, copy=True)
                for name, array in self.raw.items()}

    def raw_label(self, day):
        close = self.raw[self.meta['label_field']]
        result = np.full(len(self.ticks), np.nan, dtype=np.float32)
        if day+self.horizon >= len(self.dates):
            return result
        now, future = close[day,:len(self.ticks)], close[day+self.horizon,:len(self.ticks)]
        with np.errstate(divide='ignore', invalid='ignore'):
            ret = np.log(future.astype(np.float64)/now)
        valid = np.isfinite(ret) & (now > 0) & (future > 0) & (self.active[day,:len(self.ticks)] == 1)
        if valid.sum() > 1:
            result[valid] = (ret[valid]-ret[valid].mean()) / max(ret[valid].std(),1e-8)
        return result

    def select_factors(self, train, threshold=0.1):
        """仅依据Train日期筛选，保留原有coverage附加列。"""
        selected = {}
        for name, coverage in self.factor_coverage.items():
            idx = np.flatnonzero(coverage[train].mean(axis=0) >= threshold)
            x, scope, window = self.original_dense[name]
            columns = np.r_[idx, x.shape[-1] - 1]
            self.dense[name] = (FactorView(x, columns), scope, window)
            self.dims[name] = len(columns)
            selected[name] = columns
        return selected

    def load(self, file):
        return np.load(self.root / file, mmap_mode='r')

    def split(self, start, valid, test, end):
        """剔除跨越训练/验证边界的标签，防止未来信息泄漏。"""
        train = np.arange(max(start, self.lookback-1), valid-self.horizon)
        val, pred = np.arange(valid, test-self.horizon), np.arange(test, end)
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
