"""模型只读数据池：加载索引、映射缓存、选择标签及划分日期。"""
import json
from pathlib import Path

import numpy as np


def mmap(path, dtype, shape):
    """按需读取大矩阵，避免将全部历史因子载入内存。"""
    path = Path(path)
    if path.stat().st_size != int(np.prod(shape)) * np.dtype(dtype).itemsize:
        raise ValueError(f'{path}: 文件大小与数据维度不符')
    return np.memmap(path, dtype=dtype, mode='r', shape=shape)


class DataPool:
    def __init__(self, cfg, use_state=True):
        self.cfg = cfg
        p = Path(cfg.prepared_path)
        meta = json.loads((p / 'metadata.json').read_text(encoding='utf-8'))
        if meta['version'] != 3:
            raise ValueError('请使用新版 prepare_data.py 生成缓存')

        # 1. 索引：保留原始股票轴，预测输出时还原到该轴。
        self.dates = np.load(p / 'dates.npy')
        self.ticks = np.load(p / 'ticks.npy')
        self.stock_ids = np.load(p / 'stock_ids.npy')
        self.pv_names = np.load(p / 'pv_names.npy')
        self.fund_names = np.load(p / 'fund_names.npy')
        t, n = len(self.dates), len(self.stock_ids)
        pv, fund = len(self.pv_names)+1, len(self.fund_names)+1
        if meta['shape'] != [t, n, pv, fund]:
            raise ValueError('数据维度与索引不一致')

        # 2. 特征及有效性遮罩：日期连续布局，兼容现有 GPU 分块缓存。
        self.pv = mmap(p / 'pv.bin', '<f4', (t, n, pv))
        self.fund = mmap(p / 'fund.bin', '<f4', (t, n, fund))
        self.pv_valid = np.load(p / 'pv_valid.npy', mmap_mode='r')
        self.fund_valid = np.load(p / 'fund_valid.npy', mmap_mode='r')
        self.active = np.load(p / 'active.npy', mmap_mode='r')
        self.industry = np.load(p / 'industry.npy', mmap_mode='r')

        # 3. 只映射本次训练使用的截面标准化收益标签，不重复处理。
        info = meta['labels'][str(cfg.horizon)]
        filename = 'label.npy' if cfg.horizon == 1 else 'label_5d.npy'
        self.label = np.load(p / filename, mmap_mode='r')
        if (info['execution_lag'], info['horizon'], info['shape'], info['normalization']) != (1, cfg.horizon, [t, n], 'cross_section_zscore'):
            raise ValueError('收益标签口径不匹配')
        # 沿用训练配置输出所需的标签信息。
        self.meta = dict(meta, label=info['label'], label_source=info['label_source'],
                         label_horizon=cfg.horizon, label_metadata=info)
        for a, dtype in [(self.pv_valid, bool), (self.fund_valid, bool),
                         (self.active, bool), (self.industry, np.int32), (self.label, np.float32)]:
            if a.shape != (t, n) or a.dtype != dtype:
                raise ValueError('遮罩、行业或标签的数据轴/类型不一致')

        # 4. 状态已在离线阶段滞后一日，读取时不再 shift。
        self.state = np.empty((t, 0), dtype=np.float32)
        if use_state:
            state = meta['state']
            if cfg.state_lag != state['lag'] or np.datetime64(state['train_end']) > np.datetime64(cfg.train_end):
                raise ValueError('市场状态滞后或筛选截止日与训练配置不匹配')
            self.state = np.load(p / 'state.npy', mmap_mode='r')
            if self.state.shape != (t, state['dim']) or self.state.dtype != np.float32:
                raise ValueError('市场状态维度或类型不匹配')
        self.dims = (pv, fund, self.state.shape[1])

    def split(self):
        """按信号日划分；训练/验证的收益退出日不得跨越各自截止日。"""
        c, d = self.cfg, self.dates
        a, b, e = map(np.datetime64, (c.train_end, c.valid_end, c.test_end))
        if not a < b < e or c.lookback < 1:
            raise ValueError('日期划分或 lookback 无效')
        t = np.arange(c.lookback-1, len(d))
        offset = c.horizon + 1  # T+1成交，T+1+horizon退出
        labeled = t[t+offset < len(d)]
        train = labeled[(d[labeled+offset] <= a)]
        valid = labeled[(d[labeled] > a) & (d[labeled+offset] <= b)]
        test = t[(d[t] > b) & (d[t] <= e)]  # 末端无标签也允许预测
        if not all(map(len, (train, valid, test))):
            raise ValueError('训练、验证或测试区间为空')
        return train, valid, test
