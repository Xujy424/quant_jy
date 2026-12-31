"""Reusable exponential Hawkes likelihood fitting for intraday event streams.

Matrix convention follows Hawkess强度因子族.docx: rows are target events,
columns are source events. ``A[i, j]`` is the integrated direct excitation.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class HawkesFit:
    baseline: np.ndarray
    excitation: np.ndarray
    beta: float
    loglik: float
    n_events: np.ndarray
    success: bool

    @property
    def decay_time(self):
        return 1.0 / self.beta


def _spectral_radius(matrix):
    if matrix.size == 0:
        return 0.0
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def fit_hawkes(times, kinds, dimension, *, duration=None, beta_grid=(.02, .05, .1, .2),
               stability=0.98, min_events=8, maxiter=250):
    """Fit a nonnegative multivariate Hawkes model with one shared decay.

    Time is in seconds. The best beta in ``beta_grid`` is selected by likelihood.
    Returns None for under-sampled or invalid streams. Boundary convention has no
    pre-window history, matching the report's explicitly stated likelihood.
    """
    t = np.asarray(times, dtype=np.float64)
    k = np.asarray(kinds, dtype=np.int64)
    d = int(dimension)
    if t.ndim != 1 or k.shape != t.shape or d < 1:
        raise ValueError("times/kinds must be 1-D arrays with matching shape")
    if len(t) < max(min_events, d * 2) or not np.all(np.isfinite(t)):
        return None
    order = np.argsort(t, kind="stable")
    t, k = t[order], k[order]
    if np.any((k < 0) | (k >= d)) or np.any(np.diff(t) < 0):
        raise ValueError("invalid event type or event time")
    end = float(t[-1] if duration is None else duration)
    if not np.isfinite(end) or end <= 0 or t[0] < 0 or t[-1] > end:
        return None
    counts = np.bincount(k, minlength=d).astype(np.int64)
    best = None

    for beta in beta_grid:
        beta = float(beta)
        if not np.isfinite(beta) or beta <= 0:
            continue

        def unpack(x):
            return np.exp(x[:d]), x[d:].reshape(d, d)

        def objective(x):
            mu, a = unpack(x)
            if _spectral_radius(a) >= stability:
                return 1e6 + 1e5 * (_spectral_radius(a) - stability + 1e-4) ** 2
            state = np.zeros(d, dtype=np.float64)  # source-wise decayed event counts
            ll = 0.0
            prev = 0.0
            for ti, ki in zip(t, k):
                state *= np.exp(-beta * (ti - prev))
                intensity = mu[ki] + beta * float(a[ki] @ state)
                if intensity <= 0 or not np.isfinite(intensity):
                    return 1e100
                ll += np.log(intensity)
                state[ki] += 1.0
                prev = ti
            excitation_integral = a @ (1.0 - np.exp(-beta * np.maximum(end - t, 0.0)))
            compensator = float(mu.sum() * end + excitation_integral.sum())
            return compensator - ll

        baseline0 = np.maximum(counts / end * .65, 1e-8)
        x0 = np.r_[np.log(baseline0), np.full(d * d, np.log(.01))]
        bounds = [(-24, 12)] * d + [(0, 2.3)] * (d * d)
        # A is optimized directly, not in log coordinates.
        x0[d:] = .01
        bounds = [(-24, 12)] * d + [(0, stability)] * (d * d)
        result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": maxiter, "ftol": 1e-9})
        mu, a = unpack(result.x)
        rho = _spectral_radius(a)
        if rho >= stability or not np.all(np.isfinite(a)):
            continue
        candidate = HawkesFit(mu, a, beta, float(-result.fun), counts,
                             bool(result.success or np.isfinite(result.fun)))
        if best is None or candidate.loglik > best.loglik:
            best = candidate
    return best


def finite_horizon_integral(fit, horizon):
    """Direct kernel integral from zero to H, preserving target/source matrix axes."""
    if fit is None:
        return None
    h = max(float(horizon), 0.0)
    return fit.excitation * (-np.expm1(-fit.beta * h))

