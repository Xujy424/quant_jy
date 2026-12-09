"""只读检查原始 Signal；评估截面 Z-score 后的截尾是否必要。直接 Run。"""
from pathlib import Path
import numpy as np
import pandas as pd

# ==================== 1. 数据路径与参数 ====================
ROOT = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk')
SIGNAL_FILE = ROOT / 'signal.bin'
DATES_FILE = ROOT / 'factor_trade_dates.npy'
TICKS_FILE = ROOT / 'stock_tick.npy'
NAMES_FILE = ROOT / 'factor_name.npy'
UNIVERSE_FILE = None  # 与 prepare.py 保持一致；可选 [T,N] bool
OUTPUT = ROOT / 'signal_audit'
START, END = None, None  # 默认全样本；选预处理方案时可将 END 设为训练截止日
MODEL_FACTORS_ONLY = False  # True: 仅检查当前模型使用的 pv/fund 因子
THRESHOLDS = (3, 5, 8, 10)
CLIP = 5.0  # 与 prepare.py 的 SIGNAL_CLIP 保持一致
CHECK_MAD = False  # 可选稳健诊断（较慢）；MAD=0 不作异常判断
MAD_THRESHOLD = 8.0


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan, dtype=float), where=b > 0)


# ==================== 2. 单日截面诊断 ====================
def cross_section(raw, universe):
    """严格复现 prepare.py 截尾前的 Z-score，缺失值不参与统计。"""
    valid = np.isfinite(raw) & universe[None, :]
    count = valid.sum(axis=1)
    x = np.where(valid, raw, 0).astype(np.float64)
    mean = x.sum(axis=1) / count.clip(min=1)
    x -= mean[:, None]
    x[~valid] = 0
    std = np.sqrt(np.square(x).sum(axis=1) / count.clip(min=1))
    z = (x / np.maximum(std[:, None], 1e-6)).astype(np.float32)
    return valid, count, std, z


def mad_counts(raw, valid):
    """稳健 Z-score = |x-median|/(1.4826*MAD)，跳过全缺失及零 MAD。"""
    rows = np.flatnonzero(valid.any(axis=1))
    counts = np.zeros(len(raw), dtype=np.int64)
    denom = counts.copy()
    if len(rows):
        x = np.where(valid[rows], raw[rows], np.nan).astype(np.float64)
        x -= np.nanmedian(x, axis=1)[:, None]
        np.abs(x, out=x)
        scale = 1.4826 * np.nanmedian(x, axis=1)
        good = scale > 0
        counts[rows[good]] = (x[good] > MAD_THRESHOLD * scale[good, None]).sum(axis=1)
        denom[rows[good]] = valid[rows[good]].sum(axis=1)
    return counts, denom


# ==================== 3. 全样本扫描与保存 ====================
def main():
    dates = pd.to_datetime(np.load(DATES_FILE, allow_pickle=True).astype(str)).to_numpy(dtype='datetime64[D]')
    ticks = np.load(TICKS_FILE, allow_pickle=True).astype(str)
    names = np.load(NAMES_FILE, allow_pickle=True).astype(str)
    ids = np.flatnonzero(np.char.str_len(ticks) == 6)
    used = np.logical_or.reduce([np.char.startswith(names, p) for p in ('tick', 'snap', 'day', 'fund', 'con')])
    cols = np.flatnonzero(used) if MODEL_FACTORS_ONLY else np.arange(len(names))
    shape = (len(dates), len(names), len(ticks))
    if SIGNAL_FILE.stat().st_size != np.prod(shape) * 4:
        raise ValueError('signal.bin 字节数与 [T,F,N] float32 不匹配')
    signal = np.memmap(SIGNAL_FILE, dtype='<f4', mode='r', shape=shape)
    universe = None if UNIVERSE_FILE is None else np.load(UNIVERSE_FILE, mmap_mode='r')
    if universe is not None and (universe.shape != (len(dates), len(ticks)) or universe.dtype != bool):
        raise ValueError('股票池须为原始 [T,N] bool')
    days = np.flatnonzero((dates >= (dates[0] if START is None else np.datetime64(START))) &
                          (dates <= (dates[-1] if END is None else np.datetime64(END))))
    if not len(days) or not len(ids) or not len(cols):
        raise ValueError('检查日期、股票或因子为空')
    thresholds = sorted(set(THRESHOLDS) | {CLIP})
    f = len(cols)
    fields = ['eligible', 'finite', 'nan', 'pos_inf', 'neg_inf', 'zero', 'empty_days',
              'constant_days', 'small_std_days', 'clip_days', 'mad_count', 'mad_eligible']
    total = {k: np.zeros(f, dtype=np.int64) for k in fields}
    tails = np.zeros((len(thresholds), f), dtype=np.int64)
    raw_min, raw_max = np.full(f, np.inf), np.full(f, -np.inf)
    peak = np.full(f, -1.0)
    peak_z, peak_raw = np.full(f, np.nan), np.full(f, np.nan)
    peak_day, peak_stock = np.full(f, -1), np.full(f, -1)
    rows = []
    use = used[cols]
    ci = thresholds.index(CLIP)

    for j, day in enumerate(days, 1):
        raw = signal[day][np.ix_(cols, ids)]
        u = np.ones(len(ids), bool) if universe is None else universe[day, ids]
        valid, count, std, z = cross_section(raw, u)
        az = np.abs(z)
        total['eligible'] += int(u.sum())
        total['finite'] += count
        total['nan'] += (np.isnan(raw) & u[None, :]).sum(axis=1)
        total['pos_inf'] += (np.isposinf(raw) & u[None, :]).sum(axis=1)
        total['neg_inf'] += (np.isneginf(raw) & u[None, :]).sum(axis=1)
        total['zero'] += ((raw == 0) & valid).sum(axis=1)
        total['empty_days'] += count == 0
        total['constant_days'] += (count > 0) & (std == 0)
        total['small_std_days'] += (count > 0) & (std > 0) & (std < 1e-6)
        daily = np.array([(az > k).sum(axis=1) for k in thresholds])
        tails += daily
        total['clip_days'] += daily[ci] > 0
        raw_min = np.minimum(raw_min, np.min(raw, axis=1, where=valid, initial=np.inf))
        raw_max = np.maximum(raw_max, np.max(raw, axis=1, where=valid, initial=-np.inf))
        # 每个因子记录全期最大 |Z| 的真实样本，排除缺失值。
        a = np.where(valid, az, -1)
        stock = a.argmax(axis=1)
        best = a[np.arange(f), stock]
        update = best > peak
        idx = np.flatnonzero(update)
        peak[idx] = best[idx]
        peak_z[idx] = z[idx, stock[idx]]
        peak_raw[idx] = raw[idx, stock[idx]]
        peak_day[idx], peak_stock[idx] = day, ids[stock[idx]]
        if CHECK_MAD:
            m, d = mad_counts(raw, valid)
            total['mad_count'] += m
            total['mad_eligible'] += d
        # 日度汇总只针对当前模型使用的因子，方便识别市场异常日。
        n = count[use].sum()
        rows.append({'date': str(dates[day]), 'finite': n,
                     'clip_count': daily[ci, use].sum(), 'clip_rate': ratio(daily[ci, use].sum(), n).item(),
                     'affected_factors': int((daily[ci, use] > 0).sum()),
                     'max_abs_z': float(best[use].max()) if use.any() and best[use].max() >= 0 else np.nan})
        if j % 100 == 0 or j == len(days):
            print(f'signal audit: {j}/{len(days)}', flush=True)

    out = pd.DataFrame({'factor': names[cols], 'model_used': use, **{k: v for k, v in total.items() if not k.startswith('mad_')}})
    out['missing_rate'] = ratio(total['nan'], total['eligible'])
    out['inf_rate'] = ratio(total['pos_inf'] + total['neg_inf'], total['eligible'])
    out['zero_rate'] = ratio(total['zero'], total['finite'])
    for k, counts in zip(thresholds, tails):
        out[f'z_gt_{k:g}_count'] = counts
        out[f'z_gt_{k:g}_rate'] = ratio(counts, total['finite'])
    out['clip_count'] = tails[ci]
    out['clip_rate'] = ratio(tails[ci], total['finite'])
    out['raw_min'] = np.where(np.isfinite(raw_min), raw_min, np.nan)
    out['raw_max'] = np.where(np.isfinite(raw_max), raw_max, np.nan)
    out['max_abs_z'] = np.where(peak >= 0, peak, np.nan)
    out['peak_z'] = peak_z
    out['peak_raw'] = peak_raw
    out['peak_date'] = [str(dates[i]) if i >= 0 else '' for i in peak_day]
    out['peak_tick'] = [ticks[i] if i >= 0 else '' for i in peak_stock]
    if CHECK_MAD:
        out['mad_count'] = total['mad_count']
        out['mad_eligible'] = total['mad_eligible']
        out['mad_rate'] = ratio(total['mad_count'], total['mad_eligible'])
    out = out.sort_values(['clip_rate', 'max_abs_z'], ascending=False)
    model = out.loc[out.model_used]
    n = int(model.finite.sum()); c = int(model.clip_count.sum())
    summary = pd.DataFrame([{'start': str(dates[days[0]]), 'end': str(dates[days[-1]]),
                             'days': len(days), 'model_factors': len(model), 'clip_threshold': CLIP,
                             'finite': n, 'clip_count': c, 'clip_rate': c/n if n else np.nan,
                             'affected_factors': int((model.clip_count > 0).sum()),
                             'inf_count': int(model.pos_inf.sum() + model.neg_inf.sum()),
                             'nan_count': int(model['nan'].sum()), 'max_abs_z': model.max_abs_z.max()}])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT / 'factor_audit.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(rows).to_csv(OUTPUT / 'daily_audit.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(OUTPUT / 'summary.csv', index=False, encoding='utf-8-sig')
    print(summary.to_string(index=False))
    print(model[['factor', 'clip_count', 'clip_rate', 'max_abs_z', 'peak_date', 'peak_tick']].head(15).to_string(index=False))
    if n and c == 0:
        print('当前检查范围内，关闭该阈值的截尾不会改变模型使用的有效标准化因子值。')
    print(f'结果目录: {OUTPUT}')


if __name__ == '__main__':
    main()
