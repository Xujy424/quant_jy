"""滚动 CatBoost：每日等权 MSE，共享量化 Pool，逐日 CCC/IC 验证。"""
from pathlib import Path
from itertools import chain
from functools import partial
import sys
from time import perf_counter
import numpy as np
from catboost import CatBoostRegressor, Pool

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from CalcAlpha.baseline.cal_weight.tree_weight.backbone import (
    collect_samples, label_stats, daily_metrics, run_tree, model_candidates, tuned_params
)


def build_pool(samples, quantize_params=None, thread_count=4):
    xs, y, _, weight = samples
    pool = Pool(np.concatenate(xs, axis=0), label=y, weight=weight, thread_count=thread_count)
    if quantize_params is not None:
        pool.quantize(**quantize_params)
    return pool


def fit_model(cache, a, b, c, d, candidates, refit, valid_metric, early_stopping_rounds):
    train = collect_samples(cache, range(a, b))
    valid = collect_samples(cache, range(c, d))
    stats = label_stats(valid[2], valid[1])
    valid_pool = build_pool(valid, thread_count=candidates[0]["thread_count"])

    signature, train_pool, best = None, None, None
    quantize_keys = ('border_count', 'feature_border_type', 'nan_mode',
                     'per_float_feature_quantization', 'ignored_features',
                     'random_seed', 'task_type', 'used_ram_limit')
    for candidate in candidates:
        mark = perf_counter()
        cfg = dict(candidate)
        rounds = int(cfg['iterations'])
        if rounds < 1:
            raise ValueError('iterations 必须为正整数')
        # 分箱参数相同的候选共用量化后的训练 Pool。
        qparams = {k: cfg[k] for k in quantize_keys if k in cfg}
        current = repr(sorted(qparams.items()))
        if current != signature:
            train_pool = build_pool(train, qparams, cfg["thread_count"])
            signature = current
            print(f'  binning={perf_counter()-mark:.2f}s', flush=True)
        mark = perf_counter()

        model = CatBoostRegressor(**cfg)
        model.fit(train_pool, use_best_model=False)
        if early_stopping_rounds is None:
            metrics = daily_metrics(model.predict(valid_pool, thread_count=cfg["thread_count"]), stats)
            rounds = model.tree_count_
        else:
            # CatBoost 的逐日自定义评价不按数据块独立可加。
            # 先训练，再通过 staged_predict 选择树轮数；不假装节省训练迭代。
            best_round = 0
            best_score = -np.inf
            metrics = None
            for i, pred in enumerate(model.staged_predict(valid_pool, eval_period=1, thread_count=cfg["thread_count"]), 1):
                m = daily_metrics(pred, stats)
                if m[valid_metric] > best_score:
                    best_score, best_round, metrics = m[valid_metric], i, m
                if i-best_round >= early_stopping_rounds:
                    break
            if best_round == 0:
                continue
            rounds = best_round
            model.shrink(rounds)

        score = metrics[valid_metric]
        print(f'  {candidate}: train+valid={perf_counter()-mark:.2f}s, '
              f'{valid_metric}={score:.6f}', flush=True)
        if np.isfinite(score) and (best is None or score > best[0]):
            best = score, candidate, cfg, qparams, rounds, metrics, model

    if best is None:
        raise RuntimeError('没有有效的 CatBoost 验证结果')
    _, chosen, cfg, qparams, rounds, metrics, model = best
    del train_pool, valid_pool, train, valid, best
    if refit:
        print('  refitting...', flush=True)
        mark = perf_counter()
        cfg = dict(cfg, iterations=rounds)
        merged = collect_samples(cache, chain(range(a, b), range(c, d)))
        model = CatBoostRegressor(**cfg)
        model.fit(build_pool(merged, qparams, cfg["thread_count"]), use_best_model=False)

        print(f'  refit={perf_counter()-mark:.2f}s', flush=True)

    # CatBoost 默认回归重要性是 PredictionValuesChange，不是累计 Gain。
    importance = model.get_feature_importance(type='PredictionValuesChange')
    predict = partial(model.predict, thread_count=cfg["thread_count"])
    return predict, importance, chosen, rounds, metrics, tuned_params(candidates, chosen)


def calculate_weight(source=None, data_root=None,
                     train_days=504, valid_days=42, test_days=21,
                     lag=1, min_N_coverage=.1, winsor=(.01, .99),
                     params=None, param_grid=None, refit=True, name='sjk_catboost',
                     valid_metric='ccc', early_stopping_rounds=None, output_dir='.', prepare_workers=4):
    if early_stopping_rounds is not None and early_stopping_rounds < 1:
        raise ValueError('early_stopping_rounds 必须为正整数或 None')
    base = dict(loss_function='RMSE', iterations=200, learning_rate=.05,
                depth=6, l2_leaf_reg=3., border_count=128, nan_mode='Min',
                thread_count=16, random_seed=0, verbose=False,
                boosting_type='Plain', bootstrap_type='No', allow_writing_files=False)
    candidates = model_candidates(base, params, param_grid,
                                  [dict(depth=k) for k in (4, 6, 8)])
    fit = partial(fit_model, candidates=candidates, refit=refit,
                  valid_metric=valid_metric, early_stopping_rounds=early_stopping_rounds)
    return run_tree(fit, source, data_root, train_days, valid_days, test_days, lag,
                    min_N_coverage, winsor, name, valid_metric, refit, output_dir, prepare_workers)


if __name__ == '__main__':
    calculate_weight()
