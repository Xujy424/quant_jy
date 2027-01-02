"""按 metadata 打开数据：支持 prepared 面板和 localdata 原始字段。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


class FactorView:
    # 只记录列号，取日期块时再选列，避免复制整段历史数据。
    def __init__(self, array, columns):
        self.array, self.columns = array, columns
        self.shape = (*array.shape[:-1], len(columns))
        self.dtype = array.dtype

    def __getitem__(self, index):
        return np.take(self.array[index], self.columns, axis=-1)


class PanelDataset:
    def __init__(self, root, horizon, windows, masks=None, label_variant="zscore"):
        # 1. 读取一次 metadata，统一保存窗口、标签周期和数据容器。
        path = Path(root)
        self.root = path.parent if path.is_file() else path
        metadata = path if path.is_file() else path / 'metadata.json'
        self.meta = json.loads(metadata.read_text(encoding='utf-8'))
        self.horizon = horizon
        self.windows, self.mask_windows = dict(windows), dict(masks or {})
        self.lookback = max((*self.windows.values(), *self.mask_windows.values()))
        self.dense, self.groups, self.dims = {}, {}, {}
        self.factor_coverage, self.original_dense = {}, {}
        self.sequential = self.meta.get('source') == 'localdata'
        if self.sequential:
            self._open_localdata(label_variant)
        else:
            self._open_prepared(label_variant)

    def _open_prepared(self, label_variant):
        # 2a. prepared：只读 mmap 打开日期轴、股票池和已准备的标签。
        self.dates, self.ticks, self.stock_ids = map(self.load, ('dates.npy', 'ticks.npy', 'stock_ids.npy'))
        label_file = Path(self.meta['labels'][str(self.horizon)]['file'])
        if label_variant != 'zscore':
            label_file = label_file.with_name(f'{label_file.stem}_{label_variant}.npy')
        self.active = self.load(self.meta['masks']['active']['file'])
        self.label = self.load(label_file)

        # 按模型需求打开密集特征或单日分组节点，不提前拼接全部数据。
        for name, window in self.windows.items():
            spec = self.meta['features'][name]
            if spec.get('layout') == 'groups':
                self.groups[name] = tuple(self.load(f"{spec['file']}_{part}.npy")
                                          for part in ('indices', 'group_ptr', 'day_ptr'))
            else:
                array, scope = self.load(spec['file']), spec['scope']
                self.dense[name] = (array, scope, window)
                if spec.get('factor_coverage'):
                    self.original_dense[name] = (array, scope, window)
                    self.factor_coverage[name] = self.load(spec['factor_coverage'])
                shape = array.shape[2:] if scope == 'stock' else array.shape[1:]
                self.dims[name] = shape[0] if len(shape) == 1 else shape or 1

        # 掩码和特征使用相同的块读取接口。
        for name, window in self.mask_windows.items():
            spec = self.meta['masks'][name]
            self.dense[f'{name}_valid'] = (self.load(spec['file']), spec['scope'], window)

    def _open_localdata(self, label_variant):
        # 2b. localdata：仅打开原始字段；筹码、事件等特征由模型在设备上计算。
        from GetData import DataPool
        if label_variant != 'zscore':
            raise ValueError('localdata 当前只生成 zscore 标签')
        root = self.meta.get('root')
        self.pool = DataPool(root) if root else DataPool()
        self.dates, self.ticks = self.pool.axis.trade_dates, self.pool.axis.ticks
        self.stock_ids = np.arange(len(self.ticks))
        self.lookback = self.meta['lookback']
        self.raw = {name: self.pool.load(spec['field']) for name, spec in self.meta['features'].items()}
        self.active = self.pool.load(self.meta['active_field'])
        self._open_vwap_labels()

    def _open_vwap_labels(self):
        # VWAP 文件使用 SJK 原始轴，不能按 localdata 的日期和股票位置直接读取。
        from CalcAlpha.baseline.data_utils import load_binary
        self.label_spec = self.meta['labels'][str(self.horizon)]
        root = self.pool.root
        dates = pd.to_datetime(np.load(root / self.label_spec['dates_file'], allow_pickle=True))
        ticks = np.char.strip(np.load(root / self.label_spec['ticks_file'], allow_pickle=True).astype(str))
        self.vwap_returns = load_binary(root / self.label_spec['file'], (len(dates), len(ticks)))
        self.label_date_count = int(dates.notna().sum())
        self.label_rows = pd.Index(dates[:self.label_date_count]).get_indexer(pd.DatetimeIndex(self.dates))
        source_ids = np.flatnonzero((np.char.str_len(ticks) == 6) & np.char.isdigit(ticks) & (ticks != '000000'))
        positions = pd.Index(ticks[source_ids]).get_indexer(self.ticks)
        self.label_columns = np.full(len(self.ticks), -1, dtype=np.int64)
        matched = positions >= 0
        self.label_columns[matched] = source_ids[positions[matched]]

    def read_raw(self, day):
        # 3. 按日取数：日频 [D,N] -> [N]；分钟频 [D,241,N] -> [241,N]。
        # 先返回当日视图，Loader 再复制到连续内存，避免在 CPU 上复制两次。
        return {name: np.asarray(array[day, ..., :len(self.ticks)], dtype=np.float32)
                for name, array in self.raw.items()}

    def raw_label(self, day):
        # 4. 与原 prepare 一致：VWAP 收益偏移一行，去极值后做截面 zscore。
        result = np.full(len(self.ticks), np.nan, dtype=np.float32)
        row = int(self.label_rows[day])
        if row < 0 or row+self.label_spec['execution_lag'] >= self.label_date_count:
            return result
        matched = self.label_columns >= 0
        returns = np.full(len(self.ticks), np.nan, dtype=np.float64)
        returns[matched] = self.vwap_returns[row+self.label_spec['execution_lag'], self.label_columns[matched]]
        valid = np.isfinite(returns) & (self.active[day, :len(self.ticks)] == 1)
        values = returns[valid]
        if valid.sum() > 1:
            np.clip(values, *np.quantile(values, self.label_spec['winsor']), out=values)
            values -= values.mean()
            scale = values.std()
            if np.isfinite(scale) and scale > 0:
                result[valid] = values/scale
        return result

    def select_factors(self, train, threshold=0.1):
        # 5. 因子筛选只使用训练日期；FactorView 不复制底层特征数组。
        selected = {}
        for name, coverage in self.factor_coverage.items():
            indices = np.flatnonzero(coverage[train].mean(axis=0) >= threshold)
            array, scope, window = self.original_dense[name]
            columns = np.r_[indices, array.shape[-1] - 1]
            self.dense[name] = (FactorView(array, columns), scope, window)
            self.dims[name] = len(columns)
            selected[name] = columns
        return selected

    def load(self, file):
        return np.load(self.root / file, mmap_mode='r')

    def split(self, start, valid, test, end):
        # 6. 划分日期，剔除标签跨界；保留必要的空窗口和未来信息检查。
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
