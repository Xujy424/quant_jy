"""独立离线预处理入口：原始二进制 -> 可复用训练缓存。"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from config import DataConfig
from dataset.datapool import mmap
from preprocessing.prepare_state import prepare as prepare_state



def dates_array(path):
    a = np.load(path, allow_pickle=True)
    if a.ndim != 1:
        raise ValueError(f'{path}: 日期轴必须一维')
    d = pd.to_datetime(a.astype(str), errors='raise').to_numpy(dtype='datetime64[D]')
    if np.isnat(d).any() or np.any(d[1:] <= d[:-1]):
        raise ValueError(f'{path}: 日期轴必须严格递增且非空')
    return d


def process_features(raw, universe=None, zscore=False, clip=None):
    """[F,N] -> [N,F+1]。覆盖率和有效标志在填零前计算。"""
    valid = np.isfinite(raw)
    if universe is not None:
        valid &= universe[None, :]
    x = np.where(valid, raw, 0).astype(np.float32, copy=False)
    if zscore:
        count = valid.sum(axis=1, keepdims=True).clip(min=1)
        mean = x.sum(axis=1, keepdims=True, dtype=np.float64) / count
        x = (x.astype(np.float64) - mean)
        x[~valid] = 0
        sd = np.sqrt(np.square(x).sum(axis=1, keepdims=True) / count)
        x = (x / np.maximum(sd, 1e-6)).astype(np.float32)
    if clip is not None:
        np.clip(x, -clip, clip, out=x)
    out = np.empty((x.shape[1], x.shape[0]+1), dtype='<f4')
    out[:, :-1] = x.T
    out[:, -1] = valid.mean(axis=0)
    return out, valid.any(axis=0)


def copy_state(cfg, dates, out):
    """直接复用先前已滚动标准化、按训练期筛选的状态文件。"""
    p = cfg.state_path
    meta = json.loads((p/'metadata.json').read_text(encoding='utf-8'))
    if not np.array_equal(dates_array(p/'market_state_dates.npy'), dates):
        raise ValueError('市场状态日期轴与因子不一致')
    if np.datetime64(meta['train_end']) > np.datetime64(cfg.train_end):
        raise ValueError('状态筛选用到了更晚日期，请重新处理原始 monitor')
    n,m = meta['shape']
    names = np.load(p/'market_state_names.npy', allow_pickle=True).astype(str)
    if n != len(dates) or names.shape != (m,) or m == 0 or len(set(names)) != m:
        raise ValueError('状态轴不匹配')
    for lag, name in enumerate(('market_state.bin','market_state_lag1.bin')):
        x = mmap(p/name, '<f4', (n,m))
        np.save(out/f'state_lag{lag}.npy', np.where(np.isfinite(x),x,0).astype(np.float32))
    np.save(out/'state_names.npy',names)
    return {'dim':m,'train_end':meta['train_end'],'source':str(p),'processing':meta}


def prepare(cfg, *, zscore=False, clip=None, without_state=False, overwrite=False):
    if clip is not None and (not np.isfinite(clip) or clip <= 0):
        raise ValueError('clip 必须为正有限数')
    root, dest = Path(cfg.root), cfg.prepared_path
    if dest.exists() and not overwrite:
        raise FileExistsError(f'{dest} 已存在，使用 --overwrite 或更换 --prepared-dir')
    dates = dates_array(root/cfg.dates_file)
    ticks = np.load(root/cfg.ticks_file,allow_pickle=True).astype(str)
    names = np.load(root/cfg.names_file,allow_pickle=True).astype(str)
    if ticks.ndim != 1 or names.ndim != 1 or len(set(names)) != len(names):
        raise ValueError('股票/因子轴无效或因子重复')
    ids = np.flatnonzero(np.char.str_len(ticks)==6)
    if not len(ids) or len(set(ticks[ids])) != len(ids):
        raise ValueError('有效股票轴为空或重复')
    pv = np.flatnonzero(np.char.startswith(names,'tick') | np.char.startswith(names,'snap') | np.char.startswith(names,'day'))
    fund = np.flatnonzero(np.char.startswith(names,'fund') | np.char.startswith(names,'con'))
    if not len(pv) or not len(fund):
        raise ValueError('因子域为空')
    print('excluded factors:',np.delete(names,np.r_[pv,fund]).tolist(),flush=True)
    t,n,f = len(dates),len(ticks),len(names)
    signal = mmap(root/cfg.signal_file,'<f4',(t,f,n))
    ret = mmap(root/cfg.label_file,'<f8',(t,n))
    industry = mmap(root/cfg.industry_file,'<i4',(t,n))
    universe = np.load(root/cfg.universe_file,mmap_mode='r') if cfg.universe_file else None
    if universe is not None and (universe.shape!=(t,n) or universe.dtype!=np.bool_):
        raise ValueError('universe 必须为原始 [T,N] bool')
    n = len(ids)
    dest.parent.mkdir(parents=True,exist_ok=True)
    need = t*n*((len(pv)+len(fund)+2)*4+11)
    if shutil.disk_usage(dest.parent).free < need:
        raise OSError(f'缓存至少需要 {need/1e9:.2f} GB 额外空间')
    # 先写临时目录，完整后发布；中断不会生成可被误读的半成品缓存。
    out = Path(tempfile.mkdtemp(prefix='.prepare-',dir=dest.parent))
    try:
        state = None if without_state else copy_state(cfg,dates,out)
        np.save(out/'dates.npy',dates); np.save(out/'ticks.npy',ticks)
        np.save(out/'stock_ids.npy',ids); np.save(out/'pv_names.npy',names[pv]); np.save(out/'fund_names.npy',names[fund])
        pv_valid = np.empty((t,n),bool); fund_valid = np.empty_like(pv_valid)
        # 顺序读取每天原始矩阵，连续写入两个分域文件，不展开历史窗口。
        with (out/'pv.bin').open('wb') as a, (out/'fund.bin').open('wb') as b:
            for day in range(t):
                u = None if universe is None else universe[day,ids]
                x,v = process_features(signal[day][np.ix_(pv,ids)],u,zscore,clip)
                x.tofile(a); pv_valid[day]=v
                x,v = process_features(signal[day][np.ix_(fund,ids)],u,zscore,clip)
                x.tofile(b); fund_valid[day]=v
                if day==0 or (day+1)%100==0 or day+1==t:
                    print(f'prepare: {day+1}/{t}',flush=True)
        np.save(out/'pv_valid.npy',pv_valid); np.save(out/'fund_valid.npy',fund_valid)
        np.save(out/'active.npy',pv_valid|fund_valid)
        label = np.full((t,n),np.nan,np.float32)
        # 原始 ret[t] = VWAP[t+1]/VWAP[t]-1；信号日 t 对应 ret[t+1]。
        if t>2:
            y = np.asarray(ret[1:-1,ids],dtype=np.float32)
            y[~np.isfinite(y)] = np.nan
            label[:-2] = y
        np.save(out/'label.npy',label)
        ind = industry[:,ids].copy(); ind[ind<0] = -1
        np.save(out/'industry.npy',ind)
        meta={'version':1,'shape':[t,n,len(pv)+1,len(fund)+1],
              'label':'VWAP[t+2]/VWAP[t+1]-1','label_source':'forward one-day VWAP return',
              'zscore':zscore,'clip':clip,'state':state,'excluded_factors':np.delete(names,np.r_[pv,fund]).tolist(),
              'source_root':str(root),'source_files':{k:{'size':(root/k).stat().st_size,'mtime_ns':(root/k).stat().st_mtime_ns} for k in (cfg.signal_file,cfg.label_file,cfg.industry_file,cfg.dates_file,cfg.ticks_file,cfg.names_file)}}
        (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        if dest.exists():
            # 保留旧缓存，直到新的准备工作全部成功。
            backup=dest.with_name(dest.name+'.previous')
            if backup.exists():
                raise FileExistsError(f'{backup} 已存在，请先移走旧备份')
            dest.rename(backup)
            try: out.rename(dest)
            except BaseException:
                backup.rename(dest); raise
            shutil.rmtree(backup)
        else: out.rename(dest)
    finally:
        if out.exists(): shutil.rmtree(out)
    print(f'prepared: {dest}; shape={meta["shape"]}; state={None if state is None else state["dim"]}',flush=True)
    return meta



def prepare_5d_label(cfg):
    """仅为已有缓存新增五日标签，不重写因子、行业及市场状态。"""
    root, out = Path(cfg.root), cfg.prepared_path
    meta = json.loads((out/'metadata.json').read_text(encoding='utf-8'))
    dates = dates_array(root/cfg.dates_file)
    ticks = np.load(root/cfg.ticks_file,allow_pickle=True).astype(str)
    ids = np.load(out/'stock_ids.npy')
    if (not np.array_equal(dates,np.load(out/'dates.npy')) or
            not np.array_equal(ticks,np.load(out/'ticks.npy')) or
            not np.array_equal(ids,np.flatnonzero(np.char.str_len(ticks)==6)) or
            meta['shape'][:2]!=[len(dates),len(ids)]):
        raise ValueError('原始数据与缓存的日期/股票轴不一致')
    t,n = len(dates),len(ids)
    source = root/'vwap_ret_5.bin'
    ret = mmap(source,'<f8',(t,len(ticks)))
    label = np.full((t,n),np.nan,np.float32)
    # ret5[t] = VWAP[t+5]/VWAP[t]-1，信号 t 使用 ret5[t+1]。
    if t>6:
        y = np.asarray(ret[1:t-5,ids],dtype=np.float32)
        y[~np.isfinite(y)] = np.nan
        label[:-6] = y
    info = {'horizon':5,'execution_lag':1,'label':'VWAP[t+6]/VWAP[t+1]-1',
            'label_source':str(source),'source_size':source.stat().st_size,
            'source_mtime_ns':source.stat().st_mtime_ns,'shape':[t,n]}
    # 独立文件发布，不覆盖原有 label.npy 或 metadata.json。
    with tempfile.TemporaryDirectory(prefix='.label5-',dir=out) as tmp:
        tmp = Path(tmp)
        np.save(tmp/'label_5d.npy',label)
        (tmp/'label_5d.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
        (tmp/'label_5d.npy').replace(out/'label_5d.npy')
        (tmp/'label_5d.json').replace(out/'label_5d.json')
    print(f'prepared 5d label: {out/"label_5d.npy"}; shape={label.shape}',flush=True)
    return info

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path); 
    p.add_argument('--prepared-dir',type=Path)
    p.add_argument('--train-end'); 
    p.add_argument('--universe-file'); 
    p.add_argument('--state-dir',type=Path)
    p.add_argument('--zscore',action='store_true'); 
    p.add_argument('--clip',type=float)
    p.add_argument('--without-state',action='store_true'); 
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--prepare-5d-label',action='store_true',help='只为已有缓存新增五日 VWAP 标签')
    p.add_argument('--monitor-zip',type=Path); 
    p.add_argument('--monitor-dates',type=Path)
    a=p.parse_args(); 
    c=DataConfig()
    for k in ('root','prepared_dir','train_end','universe_file','state_dir'):
        if getattr(a,k) is not None: setattr(c,k,getattr(a,k))
    if a.prepare_5d_label:
        if a.monitor_zip or a.zscore or a.clip is not None or a.overwrite:
            p.error('--prepare-5d-label 只更新独立标签，不重新预处理因子')
        prepare_5d_label(c)
        return
    if a.monitor_zip:
        if a.without_state or not a.monitor_dates: p.error('--monitor-zip 需要 --monitor-dates，不能与 --without-state 同用')
        prepare_state(a.monitor_zip,c.state_path,a.monitor_dates,Path(c.root)/c.dates_file,c.train_end)
    prepare(c,zscore=a.zscore,clip=a.clip,without_state=a.without_state,overwrite=a.overwrite)


if __name__=='__main__': main()
