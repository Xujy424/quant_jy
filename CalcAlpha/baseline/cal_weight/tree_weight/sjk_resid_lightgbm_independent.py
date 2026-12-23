"""独立训练及评价残差 LightGBM，最终固定合成 p + r_hat。"""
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
    predict_test, run_tree
)
from CalcAlpha.baseline.cal_weight.tree_weight.lightgbm_weight import fit_model, objective_candidates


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
    return t, (x, y-p)


def predict_fused(cache, predict, gain, scores, signal, stock_valid, ts, te, min_cov, winsor):
    """以已有线性 Alpha 覆盖范围为准；无残差输入则保留线性预测。"""
    p = cache.context[ts:te]
    r = predict_test(predict, np.ones(signal.shape[1], dtype=bool),
                     signal, stock_valid, ts, te, min_cov, winsor)
    if np.isinf(r).any():
        raise FloatingPointError('残差模型预测出现 Inf')
    return p + np.nan_to_num(r, nan=0.)


def calculate_weight(source=None,data_root=None,base_name='sjk_elastic_net',
                     train_days=504,valid_days=42,test_days=21,lag=1,
                     min_N_coverage=.1,winsor=(.01,.99),
                     valid_metric='ccc',refit=True,early_stopping_rounds=20,
                     params=None,param_grid=None,gpu_devices=None,prepare_workers=8,
                     cache_dir=None,name=None,output_dir='.'):
    if valid_metric not in ('ccc','ic'):
        raise ValueError('valid_metric 必须为 ccc 或 ic')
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
    candidates, suffix = objective_candidates(cfg,params,param_grid,[{}])
    if any(c['objective'] not in ('ccc', 'regression', 'regression_l1') for c in candidates):
        raise ValueError('objective 必须为 ccc、mse 或 mae')
    name = f'sjk_resid_lightgbm_independent_{suffix}' if name is None else name
    if name == base_name:
        raise ValueError('输出名称不能覆盖原线性 Alpha')
    devices = tuple(str(dev) for dev in (gpu_devices or ()))
    if devices:
        if len(set(devices))!=len(devices) or any(
                c.get('device_type',c.get('device','cpu'))!='cuda' for c in candidates):
            raise ValueError('多卡需要不同物理 GPU，且 device_type=cuda')
        candidates = [dict(c,gpu_device_id=0) for c in candidates]
    prepare = partial(prepare_day, signal=signal, returns=returns, stock_valid=stock_valid,
                      alpha=alpha, lag=lag, min_cov=min_N_coverage, winsor=winsor)
    # 公共 LightGBM 按 objective 训练残差，按 valid_metric 选参及早停。
    fit = partial(fit_model, candidates=candidates, valid_metric=valid_metric,
                  early_stopping_rounds=early_stopping_rounds, refit=refit, groups={})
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
        gpu_devices=(4,5,6,7),
        cache_dir='/dev/shm',
        valid_metric='mse',      # 验证、选参和早停指标
        params=dict(objective='mse', device_type='cuda',gpu_device_id=0,n_jobs=12),
        param_grid=[dict(num_leaves=63,min_child_samples=1000,learning_rate=.05,n_estimators=1000)]
    )
