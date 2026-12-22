"""树模型通用样本组织及逐日评价，不依赖具体树库。"""
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from tempfile import TemporaryDirectory
from pathlib import Path
from functools import partial
import os
import numpy as np

from CalcAlpha.baseline.cal_weight.backbone import (
    process_features, load_data, rolling_cache, rolling_windows, prepare_day, window_record, save_output, window_days
)


def encode_day(x, y):
    """F×n -> n×F；保留原生 NaN，连续 float32 减少内存与复制。"""
    return np.ascontiguousarray(x.T, dtype=np.float32), np.asarray(y, dtype=np.float32)


def collect_samples(cache, days):
    """组织截面样本及每日等权权重。"""
    xs, ys = zip(*(sample for t in days if (sample := cache[t]) is not None))
    counts = np.array([len(y) for y in ys], dtype=np.int64)
    y = np.concatenate(ys)
    weight = np.repeat(
        (counts.mean() / counts).astype(np.float32), counts
    )
    return list(xs), y, counts, weight


def label_stats(counts, y):
    """预计算每日标签统计量。"""
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    y = np.asarray(y, dtype=np.float64)
    mean = np.add.reduceat(y, starts) / counts
    var = np.maximum(
        np.add.reduceat(y*y, starts) / counts - mean**2, 0.
    )
    return starts, counts, y, mean, var, np.sqrt(var)


def daily_metrics(pred, stats):
    """计算每日等权 CCC、IC 和预测值标准差。"""
    starts, counts, y, my, vy, sy = stats
    p = np.asarray(pred, dtype=np.float64)

    mp = np.add.reduceat(p, starts) / counts
    vp = np.maximum(
        np.add.reduceat(p*p, starts) / counts - mp**2, 0.
    )

    sp = np.sqrt(vp)
    cov = np.add.reduceat(p*y, starts) / counts - mp*my

    den_ic = sp*sy
    den_ccc = vp+vy+(mp-my)**2

    ic = np.divide(cov, den_ic, out=np.zeros_like(cov),
                   where=den_ic > 1e-12)

    ccc = np.divide(2*cov, den_ccc, out=np.zeros_like(cov),
                    where=den_ccc > 1e-12)

    return dict(
        ccc=np.clip(ccc, -1., 1.).mean(),
        ic=np.clip(ic, -1., 1.).mean(),
        pred_std=sp.mean()
    )



def predict_test(predict, gain, signal, stock_valid, ts, te, min_cov, winsor):
    """分块合并测试截面；测试股票池不使用未来标签。"""
    values = np.full((te-ts, signal.shape[2]), np.nan, np.float32)
    used = np.isfinite(gain) & (gain > 0)
    if not used.any():
        return values
    # 限制单批原始 X 的大小；不拼接整个历史测试区间。
    for start in range(ts, te, 8):
        xs, rows, ids = [], [], []
        for t in range(start, min(start+8, te)):
            x, _, eligible = process_features(
                signal[t], stock_valid[t], min_cov, winsor, compact=True
            )
            has = np.isfinite(x.T) @ used
            if has.any():
                ix = np.flatnonzero(eligible)[has]
                xs.append(np.ascontiguousarray(x[:, has].T, dtype=np.float32))
                rows.append(np.full(len(ix), t-ts, dtype=np.intp))
                ids.append(ix)
        if xs:
            pred = predict(xs[0] if len(xs) == 1 else np.concatenate(xs))
            values[np.concatenate(rows), np.concatenate(ids)] = pred
    return values


def run_windows(fit_model, dates, signal, stock_valid, windows,
                start, stop, min_cov, winsor, name, valid_metric, refit):
    """同一执行链路：单卡滚动缓存或多卡共享缓存。"""
    values = np.full((stop-start, signal.shape[2]), np.nan, np.float32)
    importance, records = {}, []

    mark = perf_counter()
    for a, b, c, d, ts, te, cache in windows:
        print(
            f'{name}: {ts}/{len(dates)}, '
            f'train={dates[a]:%Y-%m-%d}~{dates[b-1]:%Y-%m-%d}, '
            f'valid={dates[c]:%Y-%m-%d}~{dates[d-1]:%Y-%m-%d}, '
            f'prepare_wait={perf_counter()-mark:.2f}s, training...',
            flush=True
        )
        mark = perf_counter()
        predict, gain, chosen, rounds, metrics, tuned = fit_model(cache, a, b, c, d)
        fit_seconds = perf_counter()-mark
        mark = perf_counter()
        importance[dates[ts]] = gain
        values[ts-start:te-start] = predict_test(
            predict, gain, signal, stock_valid, ts, te, min_cov, winsor
        )
        predict_seconds = perf_counter()-mark
        del predict  # 释放上一窗口 Booster，再进入下一轮训练。
        records.append(dict(
            window_record(dates, a, b, c, d, ts, te), **chosen, refit=refit,
            best_iteration=rounds, selected=np.count_nonzero(np.isfinite(gain) & (gain > 0)),
            validation_metric=valid_metric, validation_ccc=metrics['ccc'],
            validation_ic=metrics['ic'], validation_pred_std=metrics['pred_std']
        ))
        metadata = ''.join(f', {k}={v}' for k, v in tuned.items())
        print(
            f'{name}: {ts}/{len(dates)}, trees={rounds}{metadata}, '
            f'selected={records[-1]["selected"]}, '
            f'validation_ccc={metrics["ccc"]:.6f}, '
            f'validation_ic={metrics["ic"]:.6f}, '
            f'pred_std={metrics["pred_std"]:.6f}, '
            f'fit={fit_seconds:.2f}s, test={predict_seconds:.2f}s',
            flush=True
        )
        mark = perf_counter()
    return start, values, importance, records


class SharedSamples:
    """只读、日期变长的 mmap 样本；所有 GPU 进程共享同一份 X/Y。"""

    def __init__(self, folder, features):
        folder = Path(folder)
        self.ptr = np.load(folder/'ptr.npy', mmap_mode='r')
        self.x = np.memmap(folder/'x.bin', mode='r', dtype=np.float32,
                           shape=(int(self.ptr[-1]), features))
        self.y = np.memmap(folder/'y.bin', mode='r', dtype=np.float32,
                           shape=(int(self.ptr[-1]),))

    def __getitem__(self, t):
        a, b = self.ptr[t:t+2]
        return (self.x[a:b], self.y[a:b]) if a < b else None


def prepare_shared(folder, signal, returns, stock_valid, windows,
                   lag, min_cov, winsor, prepare_workers):
    """只缓存 Train/Valid 所需日期；分批准备，顺序写盘，内存不随历史增长。"""
    folder = Path(folder)
    days = window_days(windows)
    counts = np.zeros(len(signal), dtype=np.int64)
    prepare = partial(prepare_day, signal=signal, returns=returns,
                      stock_valid=stock_valid, encode=encode_day, lag=lag,
                      min_cov=min_cov, winsor=winsor, compact=True)
    mark = perf_counter()
    print(f'shared_prepare: {len(days)} days, '
          f'cache upper bound={len(days)*signal.shape[2]*(signal.shape[1]+1)*4/2**30:.2f}GiB',
          flush=True)
    batch = 2*prepare_workers
    with ThreadPoolExecutor(max_workers=prepare_workers) as pool, \
            (folder/'x.bin').open('wb') as xf, (folder/'y.bin').open('wb') as yf:
        for i in range(0, len(days), batch):
            for t, sample in pool.map(prepare, days[i:i+batch]):
                if sample is not None:
                    x, y = sample
                    x.tofile(xf)
                    y.tofile(yf)
                    counts[t] = len(y)
    ptr = np.r_[0, np.cumsum(counts)]
    if not ptr[-1]:
        raise ValueError('没有有效训练样本')
    np.save(folder/'ptr.npy', ptr)
    np.save(folder/'stock_valid.npy', stock_valid)
    print(f'shared_prepare={perf_counter()-mark:.2f}s, days={len(days)}, '
          f'cache={ptr[-1]*(signal.shape[1]+1)*4/2**30:.2f}GiB', flush=True)


def run_gpu_block(device, fit_model, dates, signal_spec, folder, windows,
                  min_cov, winsor, name, valid_metric, refit):
    """独立进程绑定一张物理 GPU；模型后端在 fit 时才初始化 CUDA。"""
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(device)
    file, dtype, shape, offset = signal_spec
    signal = np.memmap(file, mode='r', dtype=dtype, shape=shape, offset=offset)
    stock_valid = np.load(Path(folder)/'stock_valid.npy', mmap_mode='r')
    cache = SharedSamples(folder, shape[1])
    return run_windows(
        fit_model, dates, signal, stock_valid, ((*w, cache) for w in windows),
        windows[0][4], windows[-1][5], min_cov, winsor,
        f'{name}[GPU {device}]', valid_metric, refit
    )


def run_tree(fit_model, source, data_root, train_days, valid_days, test_days,
             lag, min_cov, winsor, name, valid_metric, refit, output_dir,
             prepare_workers=4, gpu_devices=None, cache_dir=None, window_batch=1):
    """通用滚动训练；多卡可选、单卡不写中间缓存、主进程统一输出。"""
    if prepare_workers < 1 or window_batch < 1:
        raise ValueError('prepare_workers / window_batch 必须为正整数')
    dates, ticks, signal, returns, stock_valid, names, data_root = load_data(source, data_root)
    windows = list(rolling_windows(len(signal), train_days, valid_days, test_days, lag))
    values = np.full((len(dates), len(ticks)), np.nan, np.float32)
    importance, records = {}, []
    devices = tuple(gpu_devices or ())

    if not devices:
        cached = rolling_cache(
            signal, returns, stock_valid, encode_day, train_days, valid_days,
            test_days, lag, min_cov, winsor, compact=True, prepare_workers=prepare_workers,
            window_batch=window_batch
        )
        results = [run_windows(
            fit_model, dates, signal, stock_valid, cached,
            windows[0][4], windows[-1][5], min_cov, winsor, name, valid_metric, refit
        )]
    else:
        # 每个进程取得连续且互不重叠的测试窗口；只读 mmap 避免跨进程复制 X。
        starts = np.arange(0, len(windows), window_batch)
        devices = devices[:len(starts)]
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='tree_samples_', dir=cache_dir) as folder:
            prepare_shared(folder, signal, returns, stock_valid, windows,
                           lag, min_cov, winsor, prepare_workers)
            spec = (str(signal.filename), signal.dtype.str, signal.shape, signal.offset)
            blocks = np.array_split(starts, len(devices))
            with ProcessPoolExecutor(max_workers=len(devices), mp_context=get_context('spawn'),
                                     max_tasks_per_child=1) as pool:
                jobs = [pool.submit(
                    run_gpu_block, device, fit_model, dates, spec, folder,
                    windows[block[0]:block[-1]+window_batch], min_cov, winsor, name, valid_metric, refit
                ) for device, block in zip(devices, blocks)]
                results = [job.result() for job in jobs]

    for start, block, gains, rows in results:
        values[start:start+len(block)] = block
        importance.update(gains)
        records.extend(rows)
    return save_output(name, dates, ticks, values, data_root, names,
                       importance, records, 'importance', output_dir)


def model_candidates(
        base, 
        params, param_grid, 
        default_grid
    ):
    """保留显式候选字典的参数搜索方式。"""
    base = dict(base, **(params or {}))
    candidates = [dict(base, **p) for p in (
        default_grid if param_grid is None else param_grid
    )]
    if not candidates:
        raise ValueError('param_grid 不能为空')
    return candidates


# 多参数联合网格搜索
# param_grid = [
#     dict(num_leaves=k, min_child_samples=n)
#     for k in (7, 15, 31)
#     for n in (100, 500, 1000)
# ]


def tuned_params(candidates, chosen):
    """提取参与网格搜索的最优参数。"""
    return {
        k: v for k, v in chosen.items()
        if any(p.get(k) != v for p in candidates)
    }
