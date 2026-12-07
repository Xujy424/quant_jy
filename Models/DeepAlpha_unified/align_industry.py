"""将原始 [日期, 股票] 行业编码对齐到因子轴；不覆盖原始文件。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from config import DataConfig


def align(root, dates_path, ticks_path, dtype, zero_missing=False):
    root = Path(root)
    def dates(path):
        a = np.load(path, allow_pickle=True)
        return pd.to_datetime(a.astype(str), errors='raise').to_numpy(dtype='datetime64[D]')
    def ticks(path):
        return np.char.strip(np.load(path, allow_pickle=True).astype(str))
    def valid_tick(a):
        return np.array([len(x)==6 and x.isascii() and x.isdigit() and x!='000000' for x in a])
    sd, st = dates(dates_path), ticks(ticks_path)
    td, tt = dates(root/'factor_trade_dates.npy'), ticks(root/'stock_tick.npy')
    di, si = np.flatnonzero(~np.isnat(sd)), np.flatnonzero(valid_tick(st))
    if len(np.unique(sd[di])) != len(di) or len(np.unique(st[si])) != len(si):
        raise ValueError('原始有效日期或股票轴存在重复')
    if np.isnat(td).any() or len(np.unique(td))!=len(td):
        raise ValueError('目标日期轴无效')
    ti = np.flatnonzero(valid_tick(tt))
    if len(np.unique(tt[ti]))!=len(ti): raise ValueError('目标股票轴重复')
    dr = pd.Index(sd[di]).get_indexer(td)
    sr = pd.Index(st[si]).get_indexer(tt[ti])
    if (dr<0).any(): raise ValueError('存在无法匹配的目标日期')
    dst_cols, src_cols = ti[sr>=0], si[sr[sr>=0]]
    shape = (len(sd),len(st)); path=root/'industry.bin'; dt=np.dtype(dtype)
    if dt.kind not in 'iuf': raise ValueError('仅支持数值型行业编码')
    if path.stat().st_size != np.prod(shape)*dt.itemsize:
        raise ValueError(f'原始文件大小 {path.stat().st_size} 与 {shape}, {dt} 不符')
    raw=np.memmap(path,dtype=dt,mode='r',shape=shape)
    out=np.full((len(td),len(tt)),-1,dtype='<i4')
    for i,j in enumerate(di[dr]):
        v=raw[j,src_cols]
        ok=np.isfinite(v)&(v>=0)
        if zero_missing: ok &= v!=0
        u=v[ok]
        if np.any(u!=np.floor(u)) or np.any(u>np.iinfo(np.int32).max):
            raise ValueError('行业码不是 int32 范围内整数，请核实 dtype 或编码格式')
        out[i,dst_cols[ok]]=u.astype('<i4')
    if not np.any(out>=0): raise ValueError('对齐后没有任何有效行业编码，请检查源数据')
    output=root/'industry_aligned.bin'; out.tofile(output)
    print('日期匹配:',len(td),'股票匹配:',len(dst_cols),'/',len(ti))
    print('未匹配股票:',tt[ti[sr<0]].tolist())
    print('有效股票日期单元行业覆盖率:',(out[:,ti]>=0).mean())
    print('有效行业码示例:',np.unique(out[out>=0])[:40])
    print('输出:',output,out.shape,out.dtype,output.stat().st_size)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DataConfig().root)
    p.add_argument('--dates',type=Path,help='原始 dates.npy，默认根目录')
    p.add_argument('--ticks',type=Path,help='原始 stock_ticks.npy，默认根目录')
    p.add_argument('--dtype',required=True,help='原始行业编码实际 dtype，如 float64、int32')
    p.add_argument('--zero-missing',action='store_true',help='仅当确认原始编码 0 表示缺失时启用')
    a=p.parse_args()
    align(a.root,a.dates or a.root/'dates.npy',a.ticks or a.root/'stock_ticks.npy',a.dtype,a.zero_missing)
