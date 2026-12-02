"""CSV 日期×股票矩阵对齐到 DataPool 完整保留轴；预览与入库分开。"""
import io
from pathlib import Path
import re
import shutil
import tempfile
import uuid

import numpy as np
import pandas as pd
from v2.GetData.data_pool import AxisLoader


class FactorInputs:
    def __init__(self, root):
        self.root = Path(root)
        self.temp = None
        self.items = {}

    def upload(self, name, csv):
        name = Path(name).stem
        if not re.fullmatch(r"[\w-]+", name) or len(name) > 100:
            raise ValueError("文件名仅支持文字、数字、下划线和短横线")
        axis = AxisLoader(self.root, "stock")
        frame = pd.read_csv(io.StringIO(csv.lstrip('\ufeff')), index_col=0)
        dates = pd.to_datetime(frame.index.astype(str), errors="raise").normalize()
        def tick(value):
            value = str(value).strip()
            return value.zfill(6) if value.isdigit() else value
        frame.index = dates
        frame.columns = [tick(c) for c in frame.columns]
        if dates.has_duplicates or frame.columns.has_duplicates:
            raise ValueError("CSV 日期或股票列重复")
        frame = frame.apply(pd.to_numeric, errors="raise")
        frame = frame.replace([np.inf, -np.inf], np.nan)
        valid_dates = pd.DatetimeIndex(axis.trade_dates)
        ticks = pd.Index([tick(t) for t in axis.ticks])
        rows = valid_dates.intersection(frame.index)
        columns = ticks.intersection(frame.columns)
        if not len(rows) or not len(columns):
            raise ValueError("CSV 与本地日期轴或股票轴没有交集")
        identity = "upload:" + uuid.uuid4().hex
        if self.temp is None:
            self.temp = tempfile.TemporaryDirectory(prefix="single-factor-")
        path = Path(self.temp.name) / (identity[7:] + '.bin')
        shape = (len(axis.full_dates), len(axis.full_ticks))
        values = np.memmap(path, dtype='float32', mode='w+', shape=shape)
        values[:] = np.nan
        aligned = frame.reindex(index=rows, columns=columns).to_numpy(dtype='float32')
        if not np.isfinite(aligned).any():
            raise ValueError("对齐后没有有效因子值")
        values[np.ix_(valid_dates.get_indexer(rows), ticks.get_indexer(columns))] = aligned
        values.flush()
        del values
        self.items[identity] = dict(name=name, path=path, shape=shape)
        return dict(factor_name=identity, name=name, dates=len(rows), stocks=len(columns))

    def read(self, identity, base):
        item = self.items[identity]
        axis = base.data.axis
        start = axis.date_position(base.dates[0])
        values = np.memmap(item['path'], dtype='float32', mode='r', shape=item['shape'])
        frame = pd.DataFrame(np.array(values[start:start+len(base.dates), :len(base.ticks)], copy=True), index=base.dates, columns=base.ticks)
        del values
        return frame

    def save(self, identity):
        item = self.items[identity]
        axis = AxisLoader(self.root, 'stock')
        if item['shape'] != (len(axis.full_dates), len(axis.full_ticks)):
            raise ValueError("数据轴已变化，请重新上传")
        folder = self.root / 'stock' / 'factor_pool'
        if not (self.root / 'stock').exists() and (self.root / 'factor_pool').exists():
            folder = self.root / 'factor_pool'
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / (item['name'] + '.bin')
        try:
            with target.open('xb') as dest, item['path'].open('rb') as src:
                try:
                    shutil.copyfileobj(src, dest)
                except BaseException:
                    dest.close()
                    target.unlink(missing_ok=True)
                    raise
        except FileExistsError:
            raise ValueError("因子库已存在同名文件，请更改 CSV 文件名后重新上传") from None
        return dict(name=item['name'])
