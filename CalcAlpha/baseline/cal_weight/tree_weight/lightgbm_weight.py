"""滚动 LightGBM：每日等权 MSE，窗口内共享分箱，可选早停。"""
from pathlib import Path
from itertools import chain
from functools import partial
import sys
import numpy as np
import lightgbm as lgb

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from CalcAlpha.baseline.cal_weight.tree_weight.backbone import (
    collect_samples, make_feval, run_tree, model_candidates
)


def model_config(candidate):
    cfg = dict(candidate)
    rounds = int(cfg.pop('n_estimators'))
    if rounds < 1:
        raise ValueError('n_estimators 必须为正整数')
    cfg.setdefault('num_threads', cfg.pop('n_jobs', 4))
    cfg.setdefault('seed', cfg.pop('random_state', 0))
    cfg.update(metric='None', feature_pre_filter=False)
    return cfg, rounds


def build_dataset(samples, cfg, reference=None):
    xs, y, _, weight = samples
    return lgb.Dataset(xs, label=y, weight=weight, params=cfg,
                       reference=reference, free_raw_data=True)


def fit_model(cache, a, b, c, d, candidates, refit, valid_metric, early_stopping_rounds):
    train = collect_samples(cache, range(a, b))
    valid = collect_samples(cache, range(c, d))
    feval = make_feval(valid[2], valid[1], valid_metric)

    # 同分箱参数共享 Dataset；不同分箱参数显式重建。
    signature, train_set, valid_set, best = None, None, None, None
    for candidate in candidates:
        cfg, rounds = model_config(candidate)
        current = repr(sorted(lgb.Dataset(None, params=cfg).get_params().items()))
        if current != signature:
            train_set = build_dataset(train, cfg)
            valid_set = build_dataset(valid, cfg, reference=train_set)
            signature = current

        if early_stopping_rounds is None:
            # 固定轮数只评价一次，而非每轮都计算 CCC/IC。
            model = lgb.train(cfg, train_set, num_boost_round=rounds,
                              keep_training_booster=True)
            model.add_valid(valid_set, 'valid')
            metrics = {r[1]: r[2] for r in model.eval_valid(feval=feval)}
            model.free_dataset()
        else:
            model = lgb.train(
                cfg, train_set, num_boost_round=rounds,
                valid_sets=[valid_set], valid_names=['valid'], feval=feval,
                callbacks=[lgb.early_stopping(early_stopping_rounds,
                            first_metric_only=True, verbose=False), lgb.log_evaluation(0)]
            )
            metrics = dict(model.best_score['valid'])

        score = metrics[valid_metric]
        if np.isfinite(score) and (best is None or score > best[0]):
            best = (score, candidate, cfg,
                    model.best_iteration if model.best_iteration > 0 else rounds,
                    metrics, model)

    if best is None:
        raise RuntimeError('没有有效的 LightGBM 验证结果')
    _, chosen, cfg, rounds, metrics, model = best
    del train_set, valid_set, train, valid, best

    if refit:
        merged = collect_samples(cache, chain(range(a, b), range(c, d)))
        model = lgb.train(cfg, build_dataset(merged, cfg), num_boost_round=rounds)

    gain = model.feature_importance(importance_type='gain')
    return (lambda x: model.predict(x, num_threads=cfg['num_threads']),
            gain, chosen, rounds, metrics)


def calculate_weight(source=None, data_root=None,
                     train_days=504, valid_days=42, test_days=21,
                     lag=1, min_N_coverage=.1, winsor=(.01, .99),
                     params=None, param_grid=None, refit=True, name='sjk_lightgbm',
                     valid_metric='ccc', early_stopping_rounds=None, output_dir='.'):
    if valid_metric not in ('ccc', 'ic'):
        raise ValueError("valid_metric 必须为 'ccc' 或 'ic'")
    if early_stopping_rounds is not None and early_stopping_rounds < 1:
        raise ValueError('early_stopping_rounds 必须为正整数或 None')
    base = dict(objective='regression', n_estimators=200, learning_rate=.05,
                num_leaves=15, min_child_samples=100, reg_lambda=1.,
                n_jobs=4, random_state=0, verbosity=-1)
    candidates = model_candidates(base, params, param_grid,
                                  [dict(num_leaves=k) for k in (7, 15, 31)])
    fit = partial(fit_model, candidates=candidates, refit=refit,
                  valid_metric=valid_metric, early_stopping_rounds=early_stopping_rounds)
    return run_tree(fit, source, data_root, train_days, valid_days, test_days, lag,
                    min_N_coverage, winsor, name, valid_metric, refit, output_dir)


if __name__ == '__main__':
    calculate_weight()
