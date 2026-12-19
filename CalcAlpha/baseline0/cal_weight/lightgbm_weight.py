"""Rolling LightGBM with daily equal weights and validation CCC selection."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from CalcAlpha.baseline.data_utils import (
    ROOT, DATA_ROOT, load_signal, load_binary, load_stock_valid, save_factor,
)
from CalcAlpha.baseline.cal_weight.linear_weight.backbone import process_features


def prepare_samples(signal, returns, stock_valid, start, stop, lag, min_cov, winsor):
    samples = []
    for t in range(start, stop):
        x, y, eligible = process_features(
            signal[t], stock_valid[t], min_cov, winsor, raw_y=returns[t + lag]
        )
        if y is not None:
            samples.append((x[:, eligible].T, y))
    return samples


def fit_model(samples, params):
    xs, ys = zip(*samples)
    x, y = np.concatenate(xs), np.concatenate(ys)
    # Each date has the same total weight; rescale to mean weight one.
    weight = np.concatenate([np.full(len(v), 1. / len(v)) for v in ys])
    weight *= len(weight) / weight.sum()
    model = LGBMRegressor(**params)
    model.fit(x, y, sample_weight=weight)
    return model


def validation_score(model, samples):
    scores = []
    for x, y in samples:
        pred = model.booster_.predict(x, num_threads=model.n_jobs)
        covariance = np.mean((pred - pred.mean()) * (y - y.mean()))
        denominator = pred.var() + y.var() + (pred.mean() - y.mean()) ** 2
        scores.append(2 * covariance / denominator if denominator > 0 else 0.)
    return float(np.mean(scores)) if scores else -np.inf


def calculate_weight(source=ROOT, data_root=DATA_ROOT,
                     train_days=504, valid_days=42, test_days=21,
                     lag=1, min_N_coverage=.1, winsor=(.01, .99),
                     params=None, param_grid=None, refit=True,
                     name='sjk_lightgbm'):
    dates, ticks, signal = load_signal(source)
    stock_valid = load_stock_valid(dates, ticks, data_root)
    returns = load_binary(Path(source) / 'vwap_ret.bin', (len(dates), len(ticks)))
    names = np.load(Path(source) / 'factor_name.npy', allow_pickle=True)
    base = dict(objective='regression', n_estimators=200, learning_rate=.05,
                num_leaves=15, min_child_samples=100, reg_lambda=1.,
                n_jobs=4, random_state=0, verbosity=-1)
    base.update(params or {})
    # Explicit candidate dictionaries, rather than a Cartesian parameter grid.
    candidates = [dict(base, **p) for p in (
        param_grid if param_grid is not None else
        [dict(num_leaves=k) for k in (7, 15, 31)]
    )]
    values = np.full((len(dates), len(ticks)), np.nan, dtype=np.float32)
    importance, records = {}, []
    history = train_days + valid_days + 2 * lag
    for ts in range(history, len(dates), test_days):
        a = ts - history
        b = a + train_days
        c = b + lag
        d = c + valid_days
        te = min(ts + test_days, len(dates))
        train = prepare_samples(signal, returns, stock_valid, a, b,
                                lag, min_N_coverage, winsor)
        valid = prepare_samples(signal, returns, stock_valid, c, d,
                                lag, min_N_coverage, winsor)
        best_score, model, chosen = -np.inf, None, None
        for candidate in candidates:
            fitted = fit_model(train, candidate)
            score = validation_score(fitted, valid)
            if score > best_score:
                best_score, model, chosen = score, fitted, candidate
        if refit:
            model = fit_model(train + valid, chosen)
        del train, valid
        gain = model.booster_.feature_importance(importance_type='gain')
        importance[dates[ts]] = gain
        used = gain > 0
        for t in range(ts, te):
            x, _, _ = process_features(signal[t], stock_valid[t],
                                       min_N_coverage, winsor)
            pred = model.booster_.predict(x.T, num_threads=model.n_jobs)
            has = np.isfinite(x[used]).any(axis=0)
            values[t] = np.where(stock_valid[t] & has, pred, np.nan)
        records.append(dict(train_start=dates[a], train_end=dates[b-1],
                            valid_start=dates[c], valid_end=dates[d-1],
                            test_start=dates[ts], test_end=dates[te-1],
                            validation_ccc=best_score, refit=refit, **chosen))
        print(f'{name}: {ts}/{len(dates)}, validation_ccc={best_score:.6f}', flush=True)
    path = save_factor(name, dates, ticks, values, data_root)
    pd.DataFrame.from_dict(importance, orient='index', columns=names).rename_axis(
        'signal_date').to_csv(name + '_importance.csv')
    pd.DataFrame(records).to_csv(name + '_validation.csv', index=False)
    return path


if __name__ == '__main__':
    calculate_weight()
