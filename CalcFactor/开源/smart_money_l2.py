"""标准化 proc 逐笔数据适配；按股票批次读取，限制原始事件内存。"""
from pathlib import Path
from datetime import time
import numpy as np
import polars as pl


def continuous(column):
    t = pl.col(column)
    return (t.is_between(time(9, 30), time(11, 30), closed="right")
            | t.is_between(time(13), time(14, 57), closed="left"))


def direction_change(side, horizon):
    """前后h笔买方数量占比差的绝对值，不含锚点。"""
    result = np.full(len(side), np.nan)
    h, n = horizon, len(side)
    if n > 2*h:
        prefix = np.r_[0, np.cumsum(np.asarray(side) == 1)]
        count = prefix[h:] - prefix[:-h]
        result[h:n-h] = np.abs(count[h+1:] - count[:n-2*h]) / h
    return result


class L2EventProvider:
    def __init__(self, localdata, *, root=None, large_amount=300_000.,
                 order_horizon=50, batch_size=32, snapshot_interval="1m"):
        if large_amount <= 0 or order_horizon < 1 or batch_size < 1:
            raise ValueError("L2参数必须为正")
        self.axis = localdata.axis
        self.root = Path(root) if root else Path(localdata.root)/localdata.asset/'l2'
        self.large_amount, self.order_horizon = large_amount, order_horizon
        self.batch_size, self.interval = batch_size, snapshot_interval
        self._batch = None
        self._days = {}
        self._raw = {}
        self._window = None
        self._ready = {}

    def available(self, start, end, kind):
        """每市场每窗口检查一次，缺历史文件时避免逐股票重复访问共享盘。"""
        if self._window != (start,end):
            self._window = (start,end)
            self._ready.clear()
            self._days = {k:x for k,x in self._days.items() if start <= k[0] <= end}
            dates = {str(self.axis.trade_dates[d]).replace('-', '')[:8] for d in range(start,end+1)}
            self._raw = {k:x for k,x in self._raw.items() if k[0] in dates}
        if kind in self._ready:
            return self._ready[kind]
        suffixes = ('wt', 'cj') if kind == 'trade_patient' else (('wt',) if kind == 'order_impact' else ('cj', '_shot_'+self.interval))
        ready = {}
        for ex in ('sh', 'sz'):
            ready[ex] = all((self.root/'proc'/str(self.axis.trade_dates[d]).replace('-', '')[:8]/(ex+s+'.pq')).is_file()
                            for d in range(start, end+1) for s in suffixes)
        self._ready[kind] = np.array([ready['sh' if str(code).zfill(6).startswith('6') else 'sz'] for code in self.axis.ticks])
        return self._ready[kind]

    def __call__(self, start, end, stock, kind):
        if not self.available(start,end,kind)[stock]:
            return None
        batch = stock // self.batch_size
        marker = batch
        if marker != self._batch:
            self._days.clear()
            self._raw.clear()
            self._batch = marker
            left = batch*self.batch_size
            self._codes = [int(x) for x in self.axis.ticks[left:left+self.batch_size]]
        codes = self._codes
        code = int(self.axis.ticks[stock])
        parts = []
        for day in range(start, end+1):
            # 文件缺失是未知，不以短窗口替代。
            folder = self.root/'proc'/str(self.axis.trade_dates[day]).replace('-', '')[:8]
            suffixes = ('wt', 'cj') if kind == 'trade_patient' else (('wt',) if kind == 'order_impact' else ('cj', '_shot_'+self.interval))
            cache_key = (day,kind)
            if cache_key not in self._days:
                groups = {}
                for ex in ('sh', 'sz'):
                    subset = [c for c in codes if ('sh' if str(c).zfill(6).startswith('6') else 'sz') == ex]
                    if subset and all((folder/(ex+s+'.pq')).is_file() for s in suffixes):
                        groups.update(self._load(folder, ex, subset, kind))
                self._days[cache_key] = groups
            data = self._days[cache_key].get(code)
            if data is not None:
                parts.append(data)
        if not parts:
            return None
        return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}

    def _load(self, folder, exchange, codes, kind):
        def scan(suffix):
            key = (folder.name,exchange,suffix)
            if key not in self._raw:
                source = pl.scan_parquet(folder/(exchange+suffix+'.pq')).filter(pl.col('SecurityID').is_in(codes))
                columns = (['SecurityID','BarTime','AskPrice1','BidPrice1'] if suffix.startswith('_shot') else
                           ['SecurityID','ChannelNo','ApplSeqNum','TransactTime','Price','OrderQty','Side']
                           + (['BidApplSeqNum','OfferApplSeqNum'] if suffix == 'cj' else []))
                self._raw[key] = source.select(columns).collect(engine='streaming')
            return self._raw[key].lazy()
        def clean(suffix):
            return scan(suffix).filter(continuous('TransactTime') & pl.col('Price').is_finite()
                                      & (pl.col('Price') > 0) & (pl.col('OrderQty') > 0))
        if kind == 'tick_spread':
            # 每条真实成交匹配此前最近快照，不使用未来盘口，也不重复累计量。
            shots = scan('_shot_'+self.interval).filter(continuous('BarTime')).select(
                'SecurityID', pl.col('BarTime').alias('TransactTime'),
                (pl.col('AskPrice1')-pl.col('BidPrice1')).alias('key'),
                ((pl.col('AskPrice1') > 0) & (pl.col('BidPrice1') > 0)).alias('quote_valid'))
            session = (pl.col('TransactTime') >= time(13)).alias('_session')
            frame = clean('cj').select('SecurityID', 'TransactTime', 'ApplSeqNum', 'Price', 'OrderQty').with_columns(session).sort('TransactTime').join_asof(
                shots.with_columns(session).sort('TransactTime'), on='TransactTime', by=['SecurityID', '_session'], strategy='backward', check_sortedness=False
            ).filter(pl.col('quote_valid') & (pl.col('key') > 0) & pl.col('key').is_finite())
        elif kind == 'trade_patient':
            keys = ['ChannelNo', 'SecurityID', 'ApplSeqNum']
            orders = scan('wt').filter((pl.col('Price')*pl.col('OrderQty') >= self.large_amount))
            frame = clean('cj')
            for side, number, flag in ((1, 'BidApplSeqNum', 'buy_large'), (-1, 'OfferApplSeqNum', 'sell_large')):
                large = orders.filter(pl.col('Side') == side).select(*keys).unique().rename({'ApplSeqNum': number}).with_columns(pl.lit(True).alias(flag))
                frame = frame.join(large, on=['ChannelNo', 'SecurityID', number], how='left')
            frame = frame.with_columns((pl.col('buy_large').fill_null(False) | pl.col('sell_large').fill_null(False)).alias('large'))
        else:
            frame = clean('wt').filter(pl.col('Side').is_in([1,-1]))
        columns = ['SecurityID', 'TransactTime', 'ApplSeqNum', 'Price', 'OrderQty']
        columns += ['large'] if kind == 'trade_patient' else (['Side'] if kind == 'order_impact' else ['key'])
        frame = frame.select(columns).sort('SecurityID', 'TransactTime', 'ApplSeqNum').collect(engine='streaming')
        result = {}
        for group in frame.partition_by('SecurityID', maintain_order=True):
            price, volume = group['Price'].to_numpy(), group['OrderQty'].to_numpy().astype(float)
            if kind == 'trade_patient':
                key = np.full(len(price), np.nan)
                key[1:] = np.abs(price[1:]/price[:-1]-1)/volume[1:]**.25
            elif kind == 'order_impact':
                key = direction_change(group['Side'].to_numpy(), self.order_horizon)
            else:
                key = group['key'].to_numpy()
            data = dict(price=price, volume=volume, key=key)
            if kind == 'trade_patient':
                data['large'] = group['large'].to_numpy()
            result[int(group['SecurityID'][0])] = data
        return result
