"""只读已准备好的数据；不标准化、不填补、不重算标签。"""
import json
from pathlib import Path
import numpy as np


def mmap(path, dtype, shape):
    path = Path(path)
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if path.stat().st_size != expected:
        raise ValueError(f'{path}: 字节数 {path.stat().st_size} != {expected}')
    return np.memmap(path, dtype=dtype, mode='r', shape=shape)


class DataPool:
    def __init__(self, cfg, use_state=True):
        self.cfg = cfg
        p = cfg.prepared_path
        if not (p / 'metadata.json').is_file():
            raise FileNotFoundError(f'{p}: 请先独立运行 prepare_data.py')
        meta = json.loads((p / 'metadata.json').read_text(encoding='utf-8'))
        self.meta = meta
        if meta.get('version') != 1 or meta.get('label') != 'VWAP[t+2]/VWAP[t+1]-1':
            raise ValueError('缓存版本或标签口径不匹配，请重新准备数据')
        if cfg.horizon not in (1,5):
            raise ValueError('horizon 必须为 1 或 5')
        self.dates = np.load(p / 'dates.npy')
        self.ticks = np.load(p / 'ticks.npy')  # 原始输出股票轴
        self.stock_ids = np.load(p / 'stock_ids.npy')
        self.pv_names = np.load(p / 'pv_names.npy')
        self.fund_names = np.load(p / 'fund_names.npy')
        t, n, pv, fund = meta['shape']
        if (t, n, pv, fund) != (len(self.dates), len(self.stock_ids), len(self.pv_names)+1, len(self.fund_names)+1):
            raise ValueError('缓存数据轴与 metadata 不一致')
        if np.any(self.dates[1:] <= self.dates[:-1]) or np.isnat(self.dates).any():
            raise ValueError('缓存日期轴无效')
        self.pv = mmap(p / 'pv.bin', '<f4', (t,n,pv))
        self.fund = mmap(p / 'fund.bin', '<f4', (t,n,fund))
        for name, dtype in [('pv_valid', bool), ('fund_valid', bool), ('active', bool), ('label', np.float32), ('industry', np.int32)]:
            filename = 'label_5d.npy' if name=='label' and cfg.horizon==5 else name+'.npy'
            a = np.load(p / filename, mmap_mode='r')
            if a.shape != (t,n) or a.dtype != dtype:
                raise ValueError(f'{name}: 缓存形状或类型错误')
            setattr(self, name, a)
        if cfg.horizon==5:
            info = json.loads((p/'label_5d.json').read_text(encoding='utf-8'))
            if (info.get('horizon'),info.get('execution_lag'),info.get('label'),info.get('shape')) != (5,1,'VWAP[t+6]/VWAP[t+1]-1',[t,n]):
                raise ValueError('五日标签口径或数据轴不匹配')
            self.meta = dict(meta, label=info['label'], label_source=info['label_source'], label_horizon=5, label_metadata=info)
        self.state = np.zeros((t,0), np.float32)
        if use_state:
            state = meta.get('state')
            if not state:
                raise ValueError('缓存未包含市场状态，请重新准备')
            # 禁止用基于更晚训练截止日期筛选的市场状态进行更早的训练。
            if np.datetime64(state['train_end']) > np.datetime64(cfg.train_end):
                raise ValueError('市场状态筛选日期晚于训练期，请先重新准备市场状态及缓存')
            if cfg.state_lag not in (0,1):
                raise ValueError('state_lag 必须为 0 或 1')
            self.state = np.load(p / f'state_lag{cfg.state_lag}.npy', mmap_mode='r')
            if self.state.shape != (t,state['dim']) or self.state.dtype != np.float32:
                raise ValueError('市场状态缓存不匹配')
        self.dims = (pv, fund, self.state.shape[1])

    def split(self):
        c, d = self.cfg, self.dates
        a,b,e = map(np.datetime64,(c.train_end,c.valid_end,c.test_end))
        if not a < b < e or c.lookback < 1:
            raise ValueError('时间划分或 lookback 无效')
        t = np.arange(c.lookback-1,len(d))
        offset = 1 + c.horizon  # T+1成交，T+1+horizon退出
        labeled = t[t+offset < len(d)]
        train = labeled[(d[labeled]<=a)&(d[labeled+offset]<=a)]
        valid = labeled[(d[labeled]>a)&(d[labeled+offset]<=b)]
        test = t[(d[t]>b)&(d[t]<=e)]  # 末尾无标签仍预测
        if not all(map(len,(train,valid,test))):
            raise ValueError('至少一个数据集为空')
        return train,valid,test
