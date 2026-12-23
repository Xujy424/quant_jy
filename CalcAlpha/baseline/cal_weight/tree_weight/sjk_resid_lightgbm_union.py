"""固定样本外 ElasticNet Alpha + LightGBM 残差修正。"""
import os
import sys
from pathlib import Path
from functools import partial
import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from CalcAlpha.baseline.data_utils import AxisLoader, load_binary
from CalcAlpha.baseline.cal_weight.backbone import load_data, process_features
from CalcAlpha.baseline.cal_weight.tree_weight.backbone import (
    label_stats, daily_metrics, predict_test, run_tree
)
from CalcAlpha.baseline.cal_weight.tree_weight.lightgbm_weight import (
    fit_model, objective_candidates, metric_results, ic_from_moments, feval
)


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
    if np.count_nonzero(np.isfinite(alpha[t])) < 2:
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
    x = np.ascontiguousarray(x.T if keep.all() else x[:, keep].T, dtype=np.float32)
    y, p = y[keep].astype(np.float32), p[keep]
    return t, (x, y-p, np.column_stack((p,y)))


def fusion_eval(p, stats, lambdas, metric):
    """同训练损失评价融合系数；CCC/MSE 利用逐日矩，MAE 逐系数计算。"""
    starts, counts, y, my, vy, sy = stats
    p = np.asarray(p, dtype=np.float64)
    lam = np.asarray(lambdas, dtype=np.float64)[None,:]
    lam2 = lam**2
    def mean(x):
        return np.add.reduceat(x, starts)[:,None]/counts[:,None]
    mp, pp, py = mean(p), mean(p*p), mean(p*y)
    my, vy, sy = my[:,None], vy[:,None], sy[:,None]
    def evaluate(r, _):
        r = np.asarray(r, dtype=np.float64)
        if not np.isfinite(r).all():
            raise FloatingPointError('验证集残差预测出现非有限值')
        m = mp + lam*mean(r)
        v = np.maximum(pp+2*lam*mean(p*r)+lam2*mean(r*r)-m*m, 0.)
        cov = py+lam*mean(r*y)-m*my
        sd = np.sqrt(v)
        c, i = v+vy+(m-my)**2, sd*sy
        scores = dict(
            ccc=np.clip(np.divide(2*cov,c,out=np.zeros_like(cov),where=c>1e-12),-1,1).mean(axis=0),
            ic=np.clip(np.divide(cov,i,out=np.zeros_like(cov),where=i>1e-12),-1,1).mean(axis=0),
            pred_std=sd.mean(axis=0))
        if metric == 'ic':
            scores['ic'] = np.clip(ic_from_moments(cov, v, vy), -1., 1.).mean(axis=0)
        elif metric == 'mse':
            # E[(p+lambda*r-y)^2] = Var(pred)+Var(y)+(mean_pred-mean_y)^2-2Cov(pred,y)
            scores['mse'] = np.maximum(c-2*cov, 0.).mean(axis=0)
        elif metric == 'mae':
            # 逐个 lambda 计算，避免创建样本数 × lambda 数的大矩阵。
            scores['mae'] = np.array([mean(np.abs(p+v*r-y)).mean() for v in lam.ravel()])
        j = int(np.argmin(scores[metric]) if metric in ('mse', 'mae') else np.argmax(scores[metric]))
        return metric_results({k: v[j] for k, v in scores.items()}, metric) + [
            ('fusion_lambda',float(lam[0,j]),False)]
    return evaluate


def fit_residual(cache, a, b, c, d, candidates, lambdas, metric, early_stop, refit, groups):
    """融合评价；CCC/IC 训练固定以 p+r 为目标，lambda 仍由验证集选择。"""
    counts = np.diff(cache.ptr[c:d+1])
    counts = counts[counts > 0]
    if not counts.size:
        raise ValueError('验证窗口没有有效残差样本')
    p, y = cache.extra[cache.ptr[c]:cache.ptr[d]].T
    stats = label_stats(counts, y)
    linear = ({k:v for k,v,_ in feval(p, None, stats, metric)}
              if metric == 'ic' else daily_metrics(p, stats))
    predict, gain, chosen, rounds, scores, tuned = fit_model(
        cache, a, b, c, d, candidates, refit, metric, early_stop,
        evaluate_fn=fusion_eval(p, stats, lambdas, metric),
        skip_final=lambda scores: scores['fusion_lambda'] == 0, groups=groups,
        fused_objective=True
    )
    extra = dict(fusion_lambda=scores['fusion_lambda'],
                 linear_validation_ccc=linear['ccc'], linear_validation_ic=linear['ic'])
    return predict, gain, dict(chosen, **extra), rounds, scores, dict(tuned, **extra)


def predict_fused(cache, predict, gain, scores, signal, stock_valid, ts, te, min_cov, winsor):
    """以已有线性 Alpha 覆盖范围为准；无残差输入则保留线性预测。"""
    p = cache.context[ts:te]
    fusion = scores['fusion_lambda']
    if fusion == 0:
        return p
    r = predict_test(predict, np.ones(signal.shape[1], dtype=bool),
                     signal, stock_valid, ts, te, min_cov, winsor)
    if np.isinf(r).any():
        raise FloatingPointError('残差模型预测出现 Inf')
    return p + fusion*np.nan_to_num(r, nan=0.)


def calculate_weight(source=None,data_root=None,base_name='sjk_elastic_net',
                     train_days=504,valid_days=42,test_days=21,lag=1,
                     min_N_coverage=.1,winsor=(.01,.99),fusion=1.,fusion_grid=None,
                     valid_metric=None,refit=True,early_stopping_rounds=20,
                     params=None,param_grid=None,gpu_devices=None,prepare_workers=8,
                     cache_dir=None,name='sjk_resid_lightgbm_union',output_dir='.'):
    if name == base_name:
        raise ValueError('输出名称不能覆盖原线性 Alpha')
    lambdas = tuple(sorted(set((fusion,) if fusion_grid is None else fusion_grid)))
    if not lambdas or any(not np.isfinite(v) or v<0 for v in lambdas):
        raise ValueError('融合系数必须为非负有限值')
    data = load_data(source, data_root)
    dates,ticks,signal,returns,stock_valid,names,data_root = data
    alpha = load_alpha(dates,ticks,data_root,base_name)
    alpha[~stock_valid] = np.nan
    available = np.flatnonzero(np.isfinite(alpha).sum(axis=1)>=2)
    if not len(available):
        raise ValueError('线性 Alpha 无有效样本')
    first = int(available[0])
    print(f'linear OOS start={dates[first]:%Y-%m-%d}', flush=True)
    cfg = dict(objective='ccc',num_leaves=63,min_child_samples=1000,
               min_split_gain=0,learning_rate=.05,n_estimators=1000,
               feature_fraction=1.,bagging_fraction=1.,bagging_freq=0,max_bin=63,
               reg_lambda=1.,n_jobs=8,random_state=0,verbosity=-1)
    candidates, valid_metric = objective_candidates(cfg,params,param_grid,[{}],valid_metric)
    devices = tuple(str(dev) for dev in (gpu_devices or ()))
    if devices:
        if len(set(devices))!=len(devices) or any(
                c.get('device_type',c.get('device','cpu'))!='cuda' for c in candidates):
            raise ValueError('多卡需要不同物理 GPU，且 device_type=cuda')
        candidates = [dict(c,gpu_device_id=0) for c in candidates]
    prepare = partial(prepare_day, signal=signal, returns=returns, stock_valid=stock_valid,
                      alpha=alpha, lag=lag, min_cov=min_N_coverage, winsor=winsor)
    fit = partial(fit_residual, candidates=candidates, lambdas=lambdas, metric=valid_metric,
                  early_stop=early_stopping_rounds, refit=refit, groups={})
    return run_tree(
        fit, source, data_root, train_days, valid_days, test_days, lag, min_N_coverage,
        winsor, name, valid_metric, refit, output_dir, prepare_workers, devices, cache_dir,
        data=data, history_start=first, prepare=prepare, context=alpha,
        predict_window=predict_fused
    )


if __name__ == '__main__':
    os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','4')
    calculate_weight(
        fusion=1.,
        fusion_grid=(0.,.25,.5,.75,1.,1.25,1.5,1.75,2.),
        gpu_devices=(0,1,2,3,4,5,6,7),
        cache_dir='/dev/shm',
        valid_metric=None,       # 默认跟随 objective；也可显式传入同名指标
        params=dict(objective='ic', device_type='cuda',gpu_device_id=0,n_jobs=12),  # ccc / ic / mse / mae
        param_grid=[dict(num_leaves=512,min_child_samples=500,learning_rate=.05,n_estimators=500)]
    )
