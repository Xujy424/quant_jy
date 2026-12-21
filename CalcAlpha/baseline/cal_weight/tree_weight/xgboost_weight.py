"""滚动 XGBoost：每日等权 MSE，分批 QuantileDMatrix、共享直方图分箱。"""
from pathlib import Path
from itertools import chain
from functools import partial
import sys
from time import perf_counter
import numpy as np
import xgboost as xgb

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from CalcAlpha.baseline.cal_weight.tree_weight.backbone import (
    collect_samples, label_stats, daily_metrics, run_tree, model_candidates, tuned_params
)


class DayIterator(xgb.DataIter):
    """逐日提供样本；避免拼接整个原始 X 矩阵。"""
    def __init__(self, samples):
        self.xs, self.y, counts, self.weight = samples
        self.offset = np.r_[0, np.cumsum(counts)]
        self.i = 0
        super().__init__()

    def reset(self):
        self.i = 0

    def next(self, input_data):
        if self.i == len(self.xs):
            return False
        a, b = self.offset[self.i:self.i+2]
        input_data(data=self.xs[self.i], label=self.y[a:b], weight=self.weight[a:b])
        self.i += 1
        return True


def build_dataset(samples, cfg, reference=None):
    return xgb.QuantileDMatrix(DayIterator(samples), ref=reference,
                               max_bin=cfg['max_bin'], nthread=cfg['nthread'])


def feval(pred, _, stats, metric):
    return metric, float(daily_metrics(pred, stats)[metric])


def fit_model(cache, a, b, c, d, candidates, refit, valid_metric, early_stopping_rounds):
    train = collect_samples(cache, range(a, b))
    valid = collect_samples(cache, range(c, d))
    stats = label_stats(valid[2], valid[1])
    evaluate = partial(feval, stats=stats, metric=valid_metric)

    signature, train_set, valid_set, best = None, None, None, None
    for candidate in candidates:
        mark = perf_counter()
        cfg = dict(candidate)
        rounds = int(cfg.pop('n_estimators'))
        cfg.setdefault('nthread', cfg.pop('n_jobs', 4))
        cfg.setdefault('seed', cfg.pop('random_state', 0))
        if rounds < 1 or cfg.get('tree_method') != 'hist':
            raise ValueError("n_estimators 必须为正，tree_method 必须为 'hist'")
        cfg['disable_default_eval_metric'] = 1

        # QuantileDMatrix 的分箱由 max_bin 决定。
        current = (cfg['max_bin'], cfg['nthread'])
        if current != signature:
            train_set = build_dataset(train, cfg)
            valid_set = build_dataset(valid, cfg, reference=train_set)
            signature = current
            print(f'  binning={perf_counter()-mark:.2f}s', flush=True)
        mark = perf_counter()

        if early_stopping_rounds is None:
            model = xgb.train(cfg, train_set, num_boost_round=rounds)
        else:
            model = xgb.train(
                cfg, train_set, num_boost_round=rounds, evals=[(valid_set, 'valid')],
                custom_metric=evaluate, verbose_eval=False,
                callbacks=[xgb.callback.EarlyStopping(
                    rounds=early_stopping_rounds, metric_name=valid_metric,
                    data_name='valid', maximize=True, save_best=True)]
            )
            rounds = model.best_iteration + 1

        metrics = daily_metrics(model.predict(valid_set), stats)
        score = metrics[valid_metric]
        print(f'  {candidate}: train+valid={perf_counter()-mark:.2f}s, '
              f'{valid_metric}={score:.6f}', flush=True)
        if np.isfinite(score) and (best is None or score > best[0]):
            best = score, candidate, cfg, rounds, metrics, model

    if best is None:
        raise RuntimeError('没有有效的 XGBoost 验证结果')
    _, chosen, cfg, rounds, metrics, model = best
    del train_set, valid_set, train, valid, best
    if refit:
        print('  refitting...', flush=True)
        mark = perf_counter()
        merged = collect_samples(cache, chain(range(a, b), range(c, d)))
        model = xgb.train(cfg, build_dataset(merged, cfg), num_boost_round=rounds)

        print(f'  refit={perf_counter()-mark:.2f}s', flush=True)

    # total_gain 与 LightGBM 的累计分裂 gain 口径最接近，但数值不直接可比。
    gain = np.zeros(model.num_features(), dtype=np.float64)
    for key, value in model.get_score(importance_type='total_gain').items():
        gain[int(key[1:])] = value

    return model.inplace_predict, gain, chosen, rounds, metrics, tuned_params(candidates, chosen)


def calculate_weight(source=None, data_root=None,
                     train_days=504, valid_days=42, test_days=21,
                     lag=1, min_N_coverage=.1, winsor=(.01, .99),
                     params=None, param_grid=None, refit=True, name='sjk_xgboost',
                     valid_metric='ccc', early_stopping_rounds=None, output_dir='.', prepare_workers=4):
    if early_stopping_rounds is not None and early_stopping_rounds < 1:
        raise ValueError('early_stopping_rounds 必须为正整数或 None')
    base = dict(objective='reg:squarederror', tree_method='hist', n_estimators=200,
                learning_rate=.05, max_depth=4, min_child_weight=100,
                reg_lambda=1., max_bin=256, n_jobs=16, random_state=0,
                verbosity=0)
    candidates = model_candidates(base, params, param_grid,
                                  [dict(max_depth=k) for k in (3, 4, 6)])
    fit = partial(fit_model, candidates=candidates, refit=refit,
                  valid_metric=valid_metric, early_stopping_rounds=early_stopping_rounds)
    return run_tree(fit, source, data_root, train_days, valid_days, test_days, lag,
                    min_N_coverage, winsor, name, valid_metric, refit, output_dir, prepare_workers)


if __name__ == '__main__':
    calculate_weight()
