"""滚动 LightGBM：每日等权 MSE，窗口内共享分箱，可选早停。"""
from pathlib import Path
from itertools import chain
from functools import partial
import sys
from time import perf_counter
import numpy as np
import lightgbm as lgb

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from CalcAlpha.baseline.cal_weight.tree_weight.backbone import (
    collect_samples,
    label_stats,
    daily_metrics,
    run_tree,
    model_candidates,
    tuned_params
)


def model_config(candidate):
    cfg = dict(candidate)
    rounds = int(cfg.pop('n_estimators'))

    if rounds < 1:
        raise ValueError('n_estimators 必须为正整数')

    cfg.setdefault('num_threads', cfg.pop('n_jobs', 4))
    cfg.setdefault('seed', cfg.pop('random_state', 0))
    cfg.update(metric='None', feature_pre_filter=False)
    if cfg.get('device_type', cfg.get('device', 'cpu')) == 'cpu' and not cfg.get('force_row_wise'):
        cfg.setdefault('force_col_wise', True)

    return cfg, rounds


def build_dataset(samples, cfg, reference=None):
    xs, y, _, weight = samples

    return lgb.Dataset(
        xs,
        label=y,
        weight=weight,
        params=cfg,
        reference=reference,
        free_raw_data=True
    ).construct()


def feval(pred, _, stats, metric):
    """LightGBM 评价接口，首个指标用于早停。"""
    scores = daily_metrics(pred, stats)
    order = (metric, 'ic' if metric == 'ccc' else 'ccc')

    return [(k, float(scores[k]), True) for k in order] + [
        ('pred_std', float(scores['pred_std']), False)
    ]


def fit_model(cache, a, b, c, d, candidates, refit,
              valid_metric, early_stopping_rounds):

    train = collect_samples(cache, range(a, b))
    valid = collect_samples(cache, range(c, d))

    # 每个验证窗口仅计算一次标签统计量
    stats = label_stats(valid[2], valid[1])
    evaluate = partial(feval, stats=stats, metric=valid_metric)

    # 同分箱参数共享 Dataset；不同分箱参数显式重建
    signature, train_set, valid_set, best = None, None, None, None

    for candidate in candidates:
        mark = perf_counter()
        cfg, rounds = model_config(candidate)

        current = lgb.Dataset(None, params=cfg).get_params()
        if current != signature:
            train_set = build_dataset(train, cfg)
            valid_set = build_dataset(valid, cfg, reference=train_set)
            signature = current
        mark = perf_counter()

        if early_stopping_rounds is None:
            # 固定轮数：训练结束后只评价一次
            model = lgb.train(
                cfg,
                train_set,
                num_boost_round=rounds,
                keep_training_booster=True
            )
            model.add_valid(valid_set, 'valid')
            metrics = {
                r[1]: r[2]
                for r in model.eval_valid(feval=evaluate)
            }
            model.free_dataset()

        else:
            # 早停模式：每轮根据指定验证指标评价
            model = lgb.train(
                cfg,
                train_set,
                num_boost_round=rounds,
                valid_sets=[valid_set],
                valid_names=['valid'],
                feval=evaluate,
                callbacks=[
                    lgb.early_stopping(
                        early_stopping_rounds,
                        first_metric_only=True,
                        verbose=False
                    ),
                    lgb.log_evaluation(0)
                ]
            )
            metrics = dict(model.best_score['valid'])

        score = metrics[valid_metric]

        if np.isfinite(score) and (best is None or score > best[0]):
            best = (
                score,
                candidate,
                cfg,
                model.best_iteration if model.best_iteration > 0 else rounds,
                metrics,
                model
            )

    if best is None:
        raise RuntimeError('没有有效的 LightGBM 验证结果')

    _, chosen, cfg, rounds, metrics, model = best

    del train_set, valid_set, train, valid, best

    # 使用 Train + Valid 和最优参数重新训练
    if refit:
        mark = perf_counter()
        merged = collect_samples(
            cache, chain(range(a, b), range(c, d))
        )
        model = lgb.train(
            cfg,
            build_dataset(merged, cfg),
            num_boost_round=rounds
        )

    gain = model.feature_importance(importance_type='gain')
    predict = partial(model.predict, num_threads=cfg['num_threads'])

    return predict, gain, chosen, rounds, metrics, tuned_params(candidates, chosen)


def calculate_weight(
        source=None, data_root=None,
        train_days=504, valid_days=42, test_days=21,
        lag=1, min_N_coverage=.1, winsor=(.01, .99),
        params=None, param_grid=None,
        refit=True,
        name='sjk_lightgbm',
        valid_metric='ccc',
        early_stopping_rounds=10,
        output_dir='.', prepare_workers=4
    ):

    base = dict(
        objective='regression',

        # Boosting
        n_estimators=300,        # 最大迭代轮数，多少棵树
        learning_rate=.05,       # 每棵树的缩减系数

        # 树结构
        num_leaves=50,           # 单颗树有多少叶子复杂度
        max_depth=-1,            # 限制树的最大深度
        min_child_samples=100,   # 叶子节点最小样本数
        min_split_gain=0.,       # 最小分裂增益

        # 正则化 
        reg_alpha=0.,         # L1正则化
        reg_lambda=1.,        # L2正则化

        # 特征及样本采样
        feature_fraction=.7,  # 特征子采样比例
        bagging_fraction=1.,  # 样本子采样比例
        bagging_freq=0,       # 样本子采样频率

        # 分箱
        max_bin=63,           # 分箱精度与计算速度

        # 工程参数
        n_jobs=32,
        random_state=0,
        verbosity=-1
    )

    candidates = model_candidates(
        base,
        params,
        param_grid,
        [dict(num_leaves=k) for k in (31, 50, 72)]
    )

    fit = partial(
        fit_model,
        candidates=candidates,
        refit=refit,
        valid_metric=valid_metric,
        early_stopping_rounds=early_stopping_rounds
    )

    return run_tree(
        fit,
        source, data_root,
        train_days, valid_days, test_days,
        lag, min_N_coverage, winsor,
        name, valid_metric, refit, output_dir, prepare_workers
    )


if __name__ == '__main__':
    calculate_weight(
        params=dict(
            # device_type='cuda',
            # gpu_device_id=0
            feature_fraction=1
        ),
        param_grid=[
            dict(
                num_leaves=k,
                min_child_samples=n
            )
            for k in (72, 128, 256)
            for n in (50, 100, 200)
        ]
    )
