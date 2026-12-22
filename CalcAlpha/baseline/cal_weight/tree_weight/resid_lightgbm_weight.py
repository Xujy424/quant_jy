"""读取已保存的样本外 ElasticNet Alpha，只滚动训练 LightGBM 残差。"""
import os
import sys
from pathlib import Path
from itertools import chain
from functools import partial
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from multiprocessing import get_context
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from CalcAlpha.baseline.data_utils import AxisLoader, load_binary
from CalcAlpha.baseline.cal_weight.backbone import (
    load_data, process_features, rolling_windows, window_record, save_output
)
from CalcAlpha.baseline.cal_weight.tree_weight.backbone import (
    SharedSamples, collect_samples, label_stats, daily_metrics, predict_test, model_candidates
)
from CalcAlpha.baseline.cal_weight.tree_weight.lightgbm_weight import model_config, build_dataset


def load_alpha(dates, ticks, data_root, base_name):
    """按原 save_factor 的轴映射逆向读取，避免日期/股票错位。"""
    axis = AxisLoader(data_root, 'stock')
    src = load_binary(Path(data_root)/'stock/factor_pool'/f'{base_name}.bin',
                      (len(axis.full_dates), len(axis.full_ticks)))
    i = pd.DatetimeIndex(axis.trade_dates).get_indexer(dates)
    j = pd.Index(axis.ticks.astype(str)).get_indexer(np.asarray(ticks, dtype=str))
    out = np.full((len(dates), len(ticks)), np.nan, dtype=np.float32)
    a, b = i >= 0, j >= 0
    out[np.ix_(a,b)] = src[np.ix_(i[a],j[b])]
    return out


def prepare_day(t, signal, returns, stock_valid, alpha, lag, min_cov, winsor):
    """先按原口径标准化 Y，再筛选有 OOS Alpha 的股票，残差不再标准化。"""
    if np.count_nonzero(np.isfinite(alpha[t]) & stock_valid[t]) < 2:
        return t, None
    x, y, eligible = process_features(
        signal[t], stock_valid[t], min_cov, winsor, raw_y=returns[t+lag], compact=True
    )
    if y is None:
        return t, None
    p = alpha[t, eligible]
    keep = np.isfinite(p)
    if keep.sum() < 2:
        return t, None
    return t, (np.ascontiguousarray(x.T if keep.all() else x[:, keep].T, dtype=np.float32),
               y[keep].astype(np.float32), p[keep])


def prepare_shared(folder, signal, returns, stock_valid, alpha, windows,
                   lag, min_cov, winsor, workers):
    """同一日期只准备一次，供所有 GPU 进程只读共享。"""
    needed = np.zeros(len(signal), bool)
    for a,b,c,d,_,_ in windows:
        needed[a:b] = needed[c:d] = True
    days = np.flatnonzero(needed)
    counts = np.zeros(len(signal), dtype=np.int64)
    prepare = partial(prepare_day, signal=signal, returns=returns, stock_valid=stock_valid,
                      alpha=alpha, lag=lag, min_cov=min_cov, winsor=winsor)
    mark = perf_counter()
    print(f'resid_prepare: {len(days)} days, '
          f'cache upper bound={len(days)*signal.shape[2]*(signal.shape[1]+2)*4/2**30:.2f}GiB',
          flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool, \
            (folder/'x.bin').open('wb') as xf, (folder/'y.bin').open('wb') as yf, \
            (folder/'base.bin').open('wb') as pf:
        for i in range(0, len(days), 2*workers):
            for t, sample in pool.map(prepare, days[i:i+2*workers]):
                if sample is not None:
                    x, y, p = sample
                    x.tofile(xf); y.tofile(yf); p.tofile(pf)
                    counts[t] = len(y)
    ptr = np.r_[0, np.cumsum(counts)]
    if not ptr[-1]:
        raise ValueError('没有同时具备 OOS Alpha 与已实现标签的有效样本')
    np.save(folder/'ptr.npy', ptr)
    np.save(folder/'stock_valid.npy', stock_valid)
    np.save(folder/'alpha.npy', alpha)
    print(f'resid_prepare={perf_counter()-mark:.2f}s', flush=True)


def residual_samples(cache, base, days):
    days = [t for t in days if cache.ptr[t+1] > cache.ptr[t]]
    if not days:
        raise ValueError('窗口内没有有效残差样本，请检查线性 Alpha 覆盖率')
    xs, y, counts, weight = collect_samples(cache, days)
    p = np.concatenate([base[cache.ptr[t]:cache.ptr[t+1]] for t in days])
    return (xs, y-p, counts, weight), p, y


def fusion_eval(p, stats, lambdas, metric):
    """一次统计逐日矩，同时比较多个 lambda，不重复训练树。"""
    starts, counts, y, my, vy, sy = stats
    p = np.asarray(p, dtype=np.float64)
    lam = np.asarray(lambdas, dtype=np.float64)[None,:]
    def mean(x):
        return np.add.reduceat(x, starts)[:,None]/counts[:,None]
    mp, pp, py = mean(p), mean(p*p), mean(p*y)
    my, vy, sy = my[:,None], vy[:,None], sy[:,None]
    order = (metric, 'ic' if metric == 'ccc' else 'ccc')
    def evaluate(r, _):
        r = np.asarray(r, dtype=np.float64)
        if not np.isfinite(r).all():
            raise FloatingPointError('验证集残差预测出现非有限值')
        m = mp + lam*mean(r)
        v = np.maximum(pp+2*lam*mean(p*r)+lam**2*mean(r*r)-m*m, 0.)
        cov = py+lam*mean(r*y)-m*my
        sd = np.sqrt(v)
        c, i = v+vy+(m-my)**2, sd*sy
        scores = dict(
            ccc=np.clip(np.divide(2*cov,c,out=np.zeros_like(cov),where=c>1e-12),-1,1).mean(axis=0),
            ic=np.clip(np.divide(cov,i,out=np.zeros_like(cov),where=i>1e-12),-1,1).mean(axis=0),
            pred_std=sd.mean(axis=0))
        j = int(np.argmax(scores[metric]))
        return [(k,float(scores[k][j]),True) for k in order]+[
            ('pred_std',float(scores['pred_std'][j]),False), ('fusion_lambda',float(lam[0,j]),False)]
    return evaluate


def fit_model(cache, base, a,b,c,d, candidates, lambdas, metric, early_stop, refit):
    import lightgbm as lgb
    train, _, _ = residual_samples(cache,base,range(a,b))
    valid, p, y = residual_samples(cache,base,range(c,d))
    stats = label_stats(valid[2],y)
    linear = daily_metrics(p,stats)
    evaluate = fusion_eval(p,stats,lambdas,metric)
    # 仅当前窗口中相同 Dataset 参数的候选共享分箱。
    groups = {}
    for i, candidate in enumerate(candidates):
        cfg, rounds = model_config(candidate)
        signature = repr(sorted(lgb.Dataset(None,params=cfg).get_params().items()))
        groups.setdefault(signature,[]).append((i,candidate,cfg,rounds))
    best = None
    for items in groups.values():
        tr = build_dataset(train,items[0][2])
        va = build_dataset(valid,items[0][2],reference=tr)
        for i, candidate, cfg, rounds in items:
            mark = perf_counter()
            if early_stop is None:
                model = lgb.train(cfg,tr,num_boost_round=rounds,keep_training_booster=True)
                model.add_valid(va,'valid')
                scores = {r[1]:r[2] for r in model.eval_valid(feval=evaluate)}
            else:
                model = lgb.train(cfg,tr,num_boost_round=rounds,valid_sets=[va],valid_names=['valid'],
                                  feval=evaluate,keep_training_booster=True,
                                  callbacks=[lgb.early_stopping(early_stop,first_metric_only=True,verbose=False),
                                             lgb.log_evaluation(0)])
                scores = dict(model.best_score['valid'])
            model.free_dataset()
            print(f'  candidate={i+1}, fit={perf_counter()-mark:.2f}s',flush=True)
            key = (scores[metric],-i)
            if np.isfinite(key[0]) and (best is None or key>best[0]):
                best = key,candidate,cfg,model.best_iteration or rounds,scores,None if refit else model
        del tr, va, model
    if best is None:
        raise RuntimeError('无有效验证结果')
    _, chosen,cfg,rounds,scores,model = best
    fusion = scores['fusion_lambda']
    del train,valid,p,y,stats,evaluate,best
    if refit and fusion != 0:
        samples, _, _ = residual_samples(cache,base,chain(range(a,b),range(c,d)))
        ds = build_dataset(samples,cfg)
        del samples
        model = lgb.train(cfg,ds,num_boost_round=rounds,keep_training_booster=True)
        model.free_dataset()
        del ds
    gain = np.zeros(cache.x.shape[1]) if fusion == 0 else model.feature_importance(
        importance_type='gain',iteration=rounds)
    predict = None if fusion == 0 else partial(model.predict,num_iteration=rounds,num_threads=cfg['num_threads'])
    return predict,gain,chosen,rounds,scores,linear


def run_block(device, folder, signal_spec, dates, windows, candidates,
              lambdas, metric, early_stop, refit, min_cov, winsor, name):
    if device is not None:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(device)
    file,dtype,shape,offset = signal_spec
    signal = np.memmap(file,mode='r',dtype=dtype,shape=shape,offset=offset)
    stock_valid = np.load(folder/'stock_valid.npy',mmap_mode='r')
    alpha = np.load(folder/'alpha.npy',mmap_mode='r')
    cache = SharedSamples(folder,shape[1])
    base = np.memmap(folder/'base.bin',mode='r',dtype=np.float32,shape=(int(cache.ptr[-1]),))
    start, stop = windows[0][4], windows[-1][5]
    values = np.full((stop-start,shape[2]),np.nan,np.float32)
    importance, records = {}, []
    for a,b,c,d,ts,te in windows:
        mark = perf_counter()
        predict,gain,chosen,rounds,scores,linear = fit_model(
            cache,base,a,b,c,d,candidates,lambdas,metric,early_stop,refit)
        fusion = scores['fusion_lambda']
        # 合成 Alpha 以已有线性 OOS 信号的覆盖范围为准；无残差输入时保留线性预测。
        p = np.where(stock_valid[ts:te],alpha[ts:te],np.nan)
        if fusion != 0:
            r = predict_test(predict,np.ones(shape[1]),signal,stock_valid,ts,te,min_cov,winsor)
            if np.isinf(r).any():
                raise FloatingPointError("残差模型预测出现 Inf")
            p = p+fusion*np.nan_to_num(r,nan=0.)
        values[ts-start:te-start] = p
        importance[dates[ts]] = gain
        records.append(dict(window_record(dates,a,b,c,d,ts,te),**chosen,refit=refit,
                            best_iteration=rounds,fusion_lambda=fusion,
                            linear_validation_ccc=linear['ccc'],linear_validation_ic=linear['ic'],
                            validation_ccc=scores['ccc'],validation_ic=scores['ic'],
                            validation_metric=metric,validation_pred_std=scores['pred_std'],
                            selected=np.count_nonzero(gain>0)))
        print(f'{name}[{device}]: {ts}/{len(dates)}, trees={rounds}, lambda={fusion:.4g}, '
              f'linear_ccc={linear["ccc"]:.6f}, validation_ccc={scores["ccc"]:.6f}, '
              f'validation_ic={scores["ic"]:.6f}, elapsed={perf_counter()-mark:.2f}s',flush=True)
        del predict
    return start,values,importance,records


def calculate_weight(source=None,data_root=None,base_name='sjk_elastic_net',
                     train_days=504,valid_days=42,test_days=21,lag=1,
                     min_N_coverage=.1,winsor=(.01,.99),fusion=1.,fusion_grid=None,
                     valid_metric='ccc',refit=True,early_stopping_rounds=20,
                     params=None,param_grid=None,gpu_devices=None,prepare_workers=8,
                     cache_dir=None,name='sjk_resid_lightgbm',output_dir='.'):
    if name == base_name:
        raise ValueError('输出名称不能覆盖原线性 Alpha')
    if valid_metric not in ('ccc','ic') or prepare_workers < 1 or lag < 0:
        raise ValueError('请检查 valid_metric、prepare_workers 或 lag')
    if early_stopping_rounds is not None and early_stopping_rounds < 1:
        raise ValueError('early_stopping_rounds 必须为正整数或 None')
    lambdas = tuple(sorted(set((fusion,) if fusion_grid is None else fusion_grid)))
    if not lambdas or any(not np.isfinite(v) or v<0 for v in lambdas):
        raise ValueError('融合系数必须为非负有限值')
    dates,ticks,signal,returns,stock_valid,names,data_root = load_data(source,data_root)
    alpha = load_alpha(dates,ticks,data_root,base_name)
    available = np.flatnonzero((np.isfinite(alpha)&stock_valid).sum(axis=1)>=2)
    if not len(available):
        raise ValueError('线性 Alpha 无有效样本')
    first = int(available[0])
    # 从首个可用的线性 OOS 日期起建立完整 Train/Valid 历史。
    windows = [tuple(first+t for t in w) for w in
               rolling_windows(len(dates)-first,train_days,valid_days,test_days,lag)]
    print(f'linear OOS start={dates[first]:%Y-%m-%d}, '
          f'resid test start={dates[windows[0][4]]:%Y-%m-%d}',flush=True)
    cfg = dict(objective='regression',num_leaves=63,min_child_samples=1000,
               min_split_gain=0,learning_rate=.05,n_estimators=1000,
               feature_fraction=1.,bagging_fraction=1.,bagging_freq=0,max_bin=63,
               reg_lambda=1.,n_jobs=8,random_state=0,verbosity=-1)
    candidates = model_candidates(cfg,params,param_grid,[{}])
    if any(c.get('objective')!='regression' for c in candidates):
        raise ValueError('请使用 regression 目标')
    devices = tuple(str(dev) for dev in (gpu_devices or ()))
    if devices:
        if len(set(devices))!=len(devices) or any(
                c.get('device_type',c.get('device','cpu'))!='cuda' for c in candidates):
            raise ValueError('多卡需要不同物理 GPU，且 device_type=cuda')
        candidates = [dict(c,gpu_device_id=0) for c in candidates]
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True,exist_ok=True)
    # 单卡及多卡共用一条 mmap 样本路径；中间数据由 TemporaryDirectory 清理。
    spec = (str(signal.filename),signal.dtype.str,signal.shape,signal.offset)
    values = np.full(alpha.shape,np.nan,np.float32)
    importance,records = {},[]
    with TemporaryDirectory(prefix='resid_samples_',dir=cache_dir) as tmp:
        folder = Path(tmp)
        prepare_shared(folder,signal,returns,stock_valid,alpha,windows,
                       lag,min_N_coverage,winsor,prepare_workers)
        run = partial(run_block,folder=folder,signal_spec=spec,dates=dates,candidates=candidates,
                      lambdas=lambdas,metric=valid_metric,early_stop=early_stopping_rounds,
                      refit=refit,min_cov=min_N_coverage,winsor=winsor,name=name)
        if len(devices)>1:
            devices = devices[:len(windows)]
            blocks = np.array_split(np.arange(len(windows)),len(devices))
            with ProcessPoolExecutor(max_workers=len(devices),mp_context=get_context('spawn'),
                                     max_tasks_per_child=1) as pool:
                results = [pool.submit(run,device=device,windows=[windows[i] for i in block])
                           for device,block in zip(devices,blocks)]
                results = [job.result() for job in results]
        else:
            results = [run(device=devices[0] if devices else None,windows=windows)]
        for start,block,gains,rows in results:
            values[start:start+len(block)] = block
            importance.update(gains); records.extend(rows)
    return save_output(name,dates,ticks,values,data_root,names,importance,records,'importance',output_dir)


if __name__ == '__main__':
    os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','4')
    calculate_weight(
        fusion=1.,
        # fusion_grid=(0.,.25,.5,.75,1.,1.25),
        gpu_devices=(4,5,6,7),
        # cache_dir='/dev/shm',
        params=dict(device_type='cuda',gpu_device_id=0,n_jobs=8),
        param_grid=[dict(num_leaves=63,min_child_samples=1000,learning_rate=.05,n_estimators=1000)]
    )
