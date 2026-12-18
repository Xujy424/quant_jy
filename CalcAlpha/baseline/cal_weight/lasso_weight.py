"""Fixed-window rolling Lasso fitting, validation and stitched test predictions."""
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from CalcAlpha.baseline.data_utils import ROOT, DATA_ROOT, load_signal, load_binary, standardize, save_factor, load_stock_valid



def process_features(raw, eligible, winsor=(0.01, 0.99)):
    x = np.array(raw, dtype=np.float32)   # B,F,N
    x[~np.isfinite(x) | ~eligible[:, None, :]] = np.nan
    lower, upper = np.nanquantile(x, winsor, axis=2, keepdims=True)
    np.clip(x, lower, upper, out=x)
    x = standardize(x).transpose(0, 2, 1)
    return x

def prepare_samples(
        signal, returns, 
        start, stop, 
        stocks_per_day=None,
        block_size=42, 
        random_state=0,
        lag=1,
        winsor=(0.01, 0.99), 
        stock_valid=None
    ):
    """X去极值标准化，"""
    samples = []
    for left in range(start, stop, block_size):
        right = min(left + block_size, stop)
        raw = signal[left:right]   # B,F,N
        universe = stock_valid[left:right]

        raw_y = np.array(returns[left+lag: right+lag], dtype=float)
        eligible = (universe & np.isfinite(raw).any(axis=1) & np.isfinite(raw_y))

        x = process_features(raw, eligible, winsor=winsor)
        y = process_features(raw_y[:, None, :], eligible, winsor=winsor)
        y = y[:, :, 0]

        for day in range(right-left):
            ids = np.flatnonzero(eligible[day])
            rng = np.random.default_rng(random_state + left + day)
            if stocks_per_day is not None and len(ids) > stocks_per_day:
                ids = rng.choice(ids, stocks_per_day, replace=False)
            samples.append((x[day, ids].copy(), y[day, ids]))

    return samples


def select_factors(xs, min_N_coverage=0.2,min_T_coverage=0.8):
    """Select factors using only this fit's historical eligible samples."""
    day_cov = np.stack([np.isfinite(x).mean(axis=0) for x in xs], axis=0)  # (T, F)
    day_ok = day_cov >= min_N_coverage                                          # (T, F)
    return day_ok.mean(axis=0) >= min_T_coverage  

def fit_model(samples, alpha, min_N_coverage=0.2, min_T_coverage=0.8):
    """Select training factors, impute remaining missing entries, fit Lasso."""
    xs, ys = zip(*samples)
    x, y = np.concatenate(xs), np.concatenate(ys)   # TN,F
    mask = select_factors(xs, min_N_coverage, min_T_coverage)
    model = Lasso(alpha=alpha, fit_intercept=False, max_iter=5000, tol=1e-4)
    if mask.any():
        model.fit(np.nan_to_num(x[:, mask]), y)
    else:
        model.coef_ = np.empty(0, dtype=np.float32)
    model.factor_mask_ = mask
    return model


def predict_samples(model, x):
    """Apply the training factor mask and fill remaining missing features with zero."""
    return np.nan_to_num(x[..., model.factor_mask_]) @ model.coef_


def validation_score(model, samples):
    """Mean daily cross-sectional Pearson IC; constant predictions score zero."""
    scores = []
    for x, y in samples:
        pred = predict_samples(model, x) if len(y) else np.empty(0)
        if len(y) >= 2 and y.std() > 0:
            scores.append(np.corrcoef(pred, y)[0, 1] if pred.std() > 0 else 0.)
    return float(np.mean(scores)) if scores else -np.inf


def predict_block(model, signal, start, stop, block_size=21, stock_valid=None, winsor=(0.01, 0.99)):
    """Predict a test segment using fixed fitted coefficients, no test labels."""
    preds = []
    for left in range(start, stop, block_size):
        right = min(left+block_size, stop)
        raw = signal[left:right]
        universe = stock_valid[left:right]
        x = process_features(raw, universe, winsor=winsor)
        pred = predict_samples(model, x)
        preds.append(np.where(universe, pred, np.nan))
    if not preds:
        return np.empty((0, signal.shape[1]), dtype=np.float32)
    return np.concatenate(preds, axis=0)


def save_results(name, dates, ticks, values, coefficients, records, source, data_root):
    """Save stitched float32 signal, fitted factor coefficients and validation records."""
    path = save_factor(name, dates, ticks, values, data_root)
    names = np.load(Path(source)/'factor_name.npy', allow_pickle=True)
    pd.DataFrame.from_dict(
        coefficients, orient='index', columns=names
    ).rename_axis('signal_date').to_csv(name+'_weights.csv')
    pd.DataFrame(records).to_csv(name+'_validation.csv', index=False)
    return path


def calculate_weight(
        source=ROOT, data_root=DATA_ROOT, 
        train_days=504, valid_days=242, test_days=242, 
        alpha=0.001, 
        stocks_per_day=None, 
        block_size=256,
        name='sjk_lasso', 
        random_state=0,
        min_N_coverage=0.2, min_T_coverage=0.8,
        lag=1, winsor=(0.01, 0.99)
    ):
    dates, ticks, signal = load_signal(source)
    stock_valid = load_stock_valid(dates, ticks, data_root)
    returns = load_binary(Path(source)/'vwap_ret.bin', (len(dates), len(ticks)))

    values = np.full((len(dates), len(ticks)), np.nan, dtype=np.float32)
    coefficients, records = {}, []
    history = train_days + valid_days + 2*lag
    for test_start in range(history, len(dates), test_days):
        train_start = test_start-history
        train_stop = train_start+train_days
        valid_start = train_stop+lag
        valid_stop = valid_start+valid_days

        train = prepare_samples(
            signal, returns, 
            train_start, train_stop,
            stocks_per_day, 
            block_size, 
            random_state,
            lag=lag, 
            stock_valid=stock_valid, 
            winsor=winsor
        )
        model = fit_model(train, alpha, min_N_coverage, min_T_coverage)
        del train

        validation = prepare_samples(
            signal, returns, 
            valid_start, valid_stop,
            stocks_per_day, block_size, 
            random_state,
            lag=lag, 
            stock_valid=stock_valid, 
            winsor=winsor
        )
        score = validation_score(model, validation)
        del validation
        test_stop = min(test_start+test_days, len(dates))
        values[test_start:test_stop] = predict_block(
            model, signal, 
            test_start, test_stop,
            block_size, 
            stock_valid, 
            winsor=winsor
        )
        weights = np.full(signal.shape[1], np.nan, dtype=np.float32)
        weights[model.factor_mask_] = model.coef_
        coefficients[dates[test_start]] = weights
        records.append(dict(
            train_start=dates[train_start], train_end=dates[train_stop-1], 
            valid_start=dates[valid_start], valid_end=dates[valid_stop-1], 
            test_start=dates[test_start], test_end=dates[test_stop-1],
            alpha=alpha, validation_ic=score
        ))
        print(f'{name}: {test_start}/{len(dates)}, selected={(model.coef_ != 0).sum()}, validation_ic={score}', flush=True)
    return save_results(name, dates, ticks, values, coefficients, records, source, data_root)


if __name__ == '__main__':
    calculate_weight()
