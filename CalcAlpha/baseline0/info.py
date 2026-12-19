from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd


from data_utils import *


dates, ticks, signal = load_signal()
# print(np.isfinite(signal).mean(axis=1))

names = np.load(ROOT / 'factor_name.npy', allow_pickle=True)

ic_path = Path(ROOT) / 'factor_ic.bin'
ic = load_binary(ic_path, signal.shape[:2])

T = ic.shape[0]
a = np.abs(ic)
rows = np.arange(T)
names = np.load(ROOT / 'factor_name.npy', allow_pickle=True)

valid = np.isfinite(a).any(axis=1)

def _pick(stat_vec):
    """返回 (带符号 IC, 因子名) 两个 (T,) 数组。"""
    val = np.full(T, np.nan)
    idx = np.full(T, -1, dtype=int)
    m = valid
    idx[m] = np.nanargmin(np.abs(a[m] - stat_vec[m]), axis=1)
    val[m] = ic[rows[m], idx[m]]
    nm = np.full(T, '', dtype=object)
    nm[m] = names[idx[m]]
    return val, nm, idx

a_safe = np.where(valid[:, None], a, 0.0)
p_min,    n_min,    i_min    = _pick(np.nanmin(a_safe,    axis=1, keepdims=True))
p_max,    n_max,    i_max    = _pick(np.nanmax(a_safe,    axis=1, keepdims=True))
p_median, n_median, i_median = _pick(np.nanmedian(a_safe, axis=1, keepdims=True))
p_mean,   n_mean,   i_mean   = _pick(np.nanmean(a_safe,   axis=1, keepdims=True))

df = pd.DataFrame({
    'count':    np.isfinite(ic).sum(axis=1),
    'min_val':  p_min,    'min_name':    n_min,
    'max_val':  p_max,    'max_name':    n_max,
    'median_val': p_median, 'median_name': n_median,
    'mean_val': p_mean,   'mean_name':   n_mean,
}, index=dates)
print(df)   # 每日ic绝对值最大、最小、中位数、均值的因子名和ic值

cats = ['min', 'max', 'median', 'mean']
rows = []

for c in cats:
    names_col = f'{c}_name'
    val_col   = f'{c}_val'
    vc = df[names_col].value_counts()
    for factor, cnt in vc.head(3).items():           # top-3，可看多个
        mask = df[names_col] == factor
        rows.append({
            'category':  c,
            'factor':    factor,
            'count':     int(cnt),
            'ratio':     cnt / len(df),
            'avg_ic':    df.loc[mask, val_col].mean(),      # 被选中时的带符号均值
        })

summary = pd.DataFrame(rows)
print(summary)


mean_ic = np.nanmean(ic, axis=0)
abs_mean = np.abs(mean_ic)
ic_max = np.nanmax(ic, axis=0)
ic_min = np.nanmin(ic, axis=0)

order = np.argsort(-abs_mean)[:10]

top10 = pd.DataFrame({
    'name':     names[order],
    'mean_ic':  mean_ic[order],
    'ic_max':   ic_max[order],
    'ic_min':   ic_min[order],
    'icir':     mean_ic[order] / (np.nanstd(ic[:, order], axis=0) + 1e-12),
}, index=range(1, 11))
top10.index.name = 'rank'
print(top10)   # 平均ic绝对值最大的前10个因子，及其ic最大值、最小值、icir