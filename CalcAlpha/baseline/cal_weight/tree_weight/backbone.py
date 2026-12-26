"""树模型通用样本组织及逐日评价，不依赖具体树库。"""
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from tempfile import TemporaryDirectory
from pathlib import Path
from functools import partial
from contextlib import nullcontext
import os
import numpy as np

from CalcAlpha.baseline.cal_weight.backbone import (
    process_features, load_data, rolling_cache, rolling_windows, prepare_day, window_record, save_output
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


def collect_window(cache, a, b):
    """连续 mmap 窗口：原始 X 按日视图、标签连续切片，日权重口径不变。"""
    if not isinstance(cache, SharedSamples):
        return collect_samples(cache, range(a, b))
    ptr = cache.ptr[a:b+1]
    counts = np.diff(ptr)
    xs = [cache.x[i:j] for i, j in zip(ptr[:-1], ptr[1:]) if i < j]
    counts = counts[counts > 0]
    if not counts.size:
        raise ValueError('窗口没有有效训练样本')
    weight = np.repeat((counts.mean()/counts).astype(np.float32), counts)
    return xs, cache.y[ptr[0]:ptr[-1]], counts, weight


def window_features(xs, min_cov=.1):
    """按训练窗口每日有效股票截面覆盖率均值筛选因子。"""
    coverage = np.mean([np.isfinite(x).mean(axis=0) for x in xs], axis=0)
    return np.flatnonzero(coverage >= min_cov)


def select_features(samples, indices):
    """只裁剪特征列，标签、日样本数和权重不变。"""
    xs, y, counts, weight = samples
    return [x[:, indices] for x in xs], y, counts, weight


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
    used = getattr(predict, 'feature_indices', None)
    if used is None:
        used = np.flatnonzero(np.isfinite(gain) & (gain > 0))
    if not len(used):
        return values
    # 限制单批原始 X 的大小；不拼接整个历史测试区间。
    for start in range(ts, te, 8):
        xs, rows, ids = [], [], []
        for t in range(start, min(start+8, te)):
            x, _, eligible = process_features(
                signal[t], stock_valid[t], min_cov, winsor, compact=True
            )
            selected = x[used]
            has = np.isfinite(selected).any(axis=0)
            if has.any():
                ix = np.flatnonzero(eligible)[has]
                xs.append(np.ascontiguousarray(selected[:, has].T, dtype=np.float32))
                rows.append(np.full(len(ix), t-ts, dtype=np.intp))
                ids.append(ix)
        if xs:
            pred = predict(xs[0] if len(xs) == 1 else np.concatenate(xs))
            values[np.concatenate(rows), np.concatenate(ids)] = pred
    return values


def run_windows(fit_model, dates, signal, stock_valid, windows,
                start, stop, min_cov, winsor, name, valid_metric, refit, predict_window=None):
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
        values[ts-start:te-start] = (
            predict_test(predict, gain, signal, stock_valid, ts, te, min_cov, winsor)
            if predict_window is None else
            predict_window(cache, predict, gain, metrics, signal, stock_valid, ts, te, min_cov, winsor)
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
        extra = folder/'extra.bin'
        context = folder/'context.npy'
        self.extra = (np.memmap(extra, mode='r', dtype=np.float32).reshape(len(self.y), -1)
                      if extra.exists() and extra.stat().st_size else None)
        self.context = np.load(context, mmap_mode='r') if context.exists() else None

    def __getitem__(self, t):
        a, b = self.ptr[t:t+2]
        return (self.x[a:b], self.y[a:b]) if a < b else None


def prepare_shared(folder, signal, returns, stock_valid, windows,
                   lag, min_cov, winsor, prepare_workers, prepare=None, context=None,
                   *, label_variant='zscore'):
    """默认缓存 X/Y；自定义 prepare 还可附带逐样本验证信息。"""
    folder = Path(folder)
    needed = np.zeros(len(signal), dtype=bool)
    for a, b, c, d, _, _ in windows:
        needed[a:b] = needed[c:d] = True
    days = np.flatnonzero(needed)
    counts = np.zeros(len(signal), dtype=np.int64)
    custom = prepare is not None
    if not custom:
        prepare = partial(prepare_day, signal=signal, returns=returns,
                          stock_valid=stock_valid, encode=encode_day, lag=lag,
                          min_cov=min_cov, winsor=winsor, compact=True,
                          label_variant=label_variant)
    mark = perf_counter()
    print(f'shared_prepare: {len(days)} days, '
          f'X/Y cache upper bound={len(days)*signal.shape[2]*(signal.shape[1]+1)*4/2**30:.2f}GiB',
          flush=True)
    batch = 2*prepare_workers
    with ThreadPoolExecutor(max_workers=prepare_workers) as pool, \
            (folder/'x.bin').open('wb') as xf, (folder/'y.bin').open('wb') as yf, \
            ((folder/'extra.bin').open('wb') if custom else nullcontext(None)) as ef:
        for i in range(0, len(days), batch):
            for t, sample in pool.map(prepare, days[i:i+batch]):
                if sample is not None:
                    x, y, *extra = sample
                    x.tofile(xf)
                    y.tofile(yf)
                    if extra:
                        extra[0].tofile(ef)
                    counts[t] = len(y)
    ptr = np.r_[0, np.cumsum(counts)]
    if not ptr[-1]:
        raise ValueError('没有有效训练样本')
    np.save(folder/'ptr.npy', ptr)
    np.save(folder/'stock_valid.npy', stock_valid)
    if context is not None:
        np.save(folder/'context.npy', context)
    size = sum(p.stat().st_size for p in folder.glob('*.bin'))
    print(f'shared_prepare={perf_counter()-mark:.2f}s, days={len(days)}, '
          f'cache={size/2**30:.2f}GiB', flush=True)


def run_gpu_block(device, fit_model, dates, signal_spec, folder, windows,
                  min_cov, winsor, name, valid_metric, refit, predict_window=None):
    """独立进程绑定 GPU；单卡直接复用，后端在 fit 时才初始化。"""
    if device is not None:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(device)
        name = f'{name}[GPU {device}]'
    file, dtype, shape, offset = signal_spec
    signal = np.memmap(file, mode='r', dtype=dtype, shape=shape, offset=offset)
    stock_valid = np.load(Path(folder)/'stock_valid.npy', mmap_mode='r')
    cache = SharedSamples(folder, shape[1])
    return run_windows(
        fit_model, dates, signal, stock_valid, ((*w, cache) for w in windows),
        windows[0][4], windows[-1][5], min_cov, winsor,
        name, valid_metric, refit, predict_window
    )


def run_tree(fit_model, source, data_root, train_days, valid_days, test_days,
             lag, min_cov, winsor, name, valid_metric, refit, output_dir,
             prepare_workers=4, gpu_devices=None, cache_dir=None, *,
             data=None, history_start=0, prepare=None, context=None, predict_window=None,
             label_variant='zscore'):
    """通用滚动训练；默认路径不变，自定义数据及预测可复用共享缓存。"""
    if prepare_workers < 1:
        raise ValueError('prepare_workers 必须为正整数')
    dates, ticks, signal, returns, stock_valid, names, data_root = (
        load_data(source, data_root) if data is None else data
    )
    windows = [tuple(history_start+t for t in w) for w in
               rolling_windows(len(signal)-history_start, train_days, valid_days, test_days, lag)]
    values = np.full((len(dates), len(ticks)), np.nan, np.float32)
    importance, records = {}, []
    devices = tuple(gpu_devices or ())

    if not devices and prepare is None and context is None and history_start == 0:
        cached = rolling_cache(
            signal, returns, stock_valid, encode_day, train_days, valid_days,
            test_days, lag, min_cov, winsor, compact=True, prepare_workers=prepare_workers,
            label_variant=label_variant
        )
        results = [run_windows(
            fit_model, dates, signal, stock_valid, cached,
            windows[0][4], windows[-1][5], min_cov, winsor, name, valid_metric, refit, predict_window
        )]
    else:
        # 每个进程取得连续且互不重叠的测试窗口；只读 mmap 避免跨进程复制 X。
        devices = devices[:len(windows)]
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='tree_samples_', dir=cache_dir) as folder:
            prepare_shared(folder, signal, returns, stock_valid, windows,
                           lag, min_cov, winsor, prepare_workers, prepare, context,
                           label_variant=label_variant)
            spec = (str(signal.filename), signal.dtype.str, signal.shape, signal.offset)
            if not devices:
                results = [run_gpu_block(None, fit_model, dates, spec, folder, windows,
                           min_cov, winsor, name, valid_metric, refit, predict_window)]
            else:
                blocks = np.array_split(np.arange(len(windows)), len(devices))
                with ProcessPoolExecutor(max_workers=len(devices), mp_context=get_context('spawn'),
                                         max_tasks_per_child=1) as pool:
                    jobs = [pool.submit(
                        run_gpu_block, device, fit_model, dates, spec, folder,
                        [windows[i] for i in block], min_cov, winsor, name, valid_metric, refit,
                        predict_window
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
