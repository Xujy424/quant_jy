"""Reusable exponential Hawkes likelihood fitting for intraday event streams.

Matrix convention follows Hawkess强度因子族.docx: rows are target events,
columns are source events. ``A[i, j]`` is the integrated direct excitation.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
try:
    from numba import njit
except ImportError:
    njit = None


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


if njit is not None:
    @njit(nogil=True)
    def _states_numba(times, kinds, dimension, beta):
        states = np.zeros((len(times), dimension), dtype=np.float64)
        state = np.zeros(dimension, dtype=np.float64)
        previous = 0.0
        for i in range(len(times)):
            ti = times[i]
            decay = np.exp(-beta * (ti - previous))
            for source in range(dimension):
                state[source] *= decay
                states[i, source] = state[source]
            state[kinds[i]] += 1.0
            previous = ti
        return states

    @njit(nogil=True)
    def _objective_gradient_2d(x, states, kinds, beta, end, source_integral, stability):
        mu0, mu1 = np.exp(x[0]), np.exp(x[1])
        a00, a01, a10, a11 = x[2], x[3], x[4], x[5]
        gap = np.sqrt(max(((a00 - a11) / 2) ** 2 + a01 * a10, 0.0))
        radius = (a00 + a11) / 2 + gap
        gradient = np.zeros(6, dtype=np.float64)
        if radius >= stability:
            delta = radius - stability + 1e-4
            if gap > 1e-12:
                gradient[2] = 2e5 * delta * (.5 + (a00 - a11) / (4 * gap))
                gradient[3] = 2e5 * delta * a10 / (2 * gap)
                gradient[4] = 2e5 * delta * a01 / (2 * gap)
                gradient[5] = 2e5 * delta * (.5 - (a00 - a11) / (4 * gap))
            else:
                gradient[2] = gradient[5] = 1e5 * delta
            return 1e6 + 1e5 * delta ** 2, gradient

        gmu0, gmu1 = mu0 * end, mu1 * end
        ga00, ga01 = source_integral[0], source_integral[1]
        ga10, ga11 = source_integral[0], source_integral[1]
        loss = (mu0 + mu1) * end + (a00 + a10) * source_integral[0] + (a01 + a11) * source_integral[1]
        for i in range(len(kinds)):
            if kinds[i] == 0:
                intensity = mu0 + beta * (a00 * states[i, 0] + a01 * states[i, 1])
            else:
                intensity = mu1 + beta * (a10 * states[i, 0] + a11 * states[i, 1])
            if intensity <= 0 or not np.isfinite(intensity):
                return 1e100, gradient
            inv = 1.0 / intensity
            loss -= np.log(intensity)
            if kinds[i] == 0:
                gmu0 -= mu0 * inv
                ga00 -= beta * states[i, 0] * inv
                ga01 -= beta * states[i, 1] * inv
            else:
                gmu1 -= mu1 * inv
                ga10 -= beta * states[i, 0] * inv
                ga11 -= beta * states[i, 1] * inv
        gradient[0], gradient[1] = gmu0, gmu1
        gradient[2], gradient[3], gradient[4], gradient[5] = ga00, ga01, ga10, ga11
        return loss, gradient


def _spectral_radius(matrix):
    if matrix.size == 0:
        return 0.0
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def fit_hawkes(times, kinds, dimension, *, duration=None, beta_grid=(.02, .05, .1, .2),
               stability=0.98, min_events=8, maxiter=250, assume_sorted=False):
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
    if not assume_sorted:
        order = np.argsort(t, kind="stable")
        t, k = t[order], k[order]
    if np.any((k < 0) | (k >= d)) or (not assume_sorted and np.any(np.diff(t) < 0)):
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

        # The event-history recursion depends on beta, but not on optimizer
        # parameters. Build it once per beta instead of replaying every event
        # for each L-BFGS objective evaluation.
        if njit is not None:
            states = _states_numba(t, k, d, beta)
        else:
            states = np.empty((len(t), d), dtype=np.float64)
            state = np.zeros(d, dtype=np.float64)
            previous = 0.0
            for i, (ti, ki) in enumerate(zip(t, k)):
                state *= np.exp(-beta * (ti - previous))
                states[i] = state
                state[ki] += 1.0
                previous = ti
        end_basis = -np.expm1(-beta * np.maximum(end - t, 0.0))
        source_integral = np.bincount(k, weights=end_basis, minlength=d)

        def unpack(x):
            return np.exp(x[:d]), x[d:].reshape(d, d)

        def objective_and_gradient(x):
            if d == 2 and njit is not None:
                return _objective_gradient_2d(x, states, k, beta, end,
                                              source_integral, stability)
            mu, a = unpack(x)
            if d == 2:
                gap = np.sqrt(max(((a[0, 0] - a[1, 1]) / 2) ** 2
                                  + a[0, 1] * a[1, 0], 0.0))
                radius = float((a[0, 0] + a[1, 1]) / 2 + gap)
            else:
                radius = _spectral_radius(a)
            if radius >= stability:
                if d == 2:
                    if gap > 1e-12:
                        radius_gradient = np.array([
                            [.5 + (a[0, 0] - a[1, 1]) / (4 * gap), a[1, 0] / (2 * gap)],
                            [a[0, 1] / (2 * gap), .5 - (a[0, 0] - a[1, 1]) / (4 * gap)],
                        ])
                    else:
                        radius_gradient = np.eye(2) * .5
                else:
                    values, left_vectors = np.linalg.eig(a.T)
                    index = int(np.argmin(np.abs(values - radius)))
                    left = np.real(left_vectors[:, index])
                    right_values, right_vectors = np.linalg.eig(a)
                    index = int(np.argmin(np.abs(right_values - radius)))
                    right = np.real(right_vectors[:, index])
                    scale = float(left @ right)
                    radius_gradient = (np.outer(left, right) / scale if abs(scale) > 1e-12
                                       else np.zeros_like(a))
                delta = radius - stability + 1e-4
                gradient = np.r_[np.zeros(d), 2e5 * delta * radius_gradient.ravel()]
                return 1e6 + 1e5 * delta ** 2, gradient
            intensity = mu[k] + beta * np.einsum("ij,ij->i", a[k], states, optimize=False)
            if np.any(intensity <= 0) or not np.all(np.isfinite(intensity)):
                return 1e100, np.zeros(d + d * d)
            compensator = mu.sum() * end + np.sum(a * source_integral[None, :])
            inverse = 1.0 / intensity
            grad_mu = mu * (end - np.bincount(k, weights=inverse, minlength=d))
            grad_a = np.broadcast_to(source_integral, (d, d)).copy()
            np.add.at(grad_a, k, -beta * states * inverse[:, None])
            return float(compensator - np.log(intensity).sum()), np.r_[grad_mu, grad_a.ravel()]

        baseline0 = np.maximum(counts / end * .65, 1e-8)
        x0 = np.r_[np.log(baseline0), np.full(d * d, np.log(.01))]
        # A is optimized directly, not in log coordinates.
        bounds = [(-24, 12)] * d + [(0, stability)] * (d * d)
        result = minimize(objective_and_gradient, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                          options={"maxiter": maxiter, "ftol": 1e-9})
        mu, a = unpack(result.x)
        rho = _spectral_radius(a)
        if rho >= stability or not np.all(np.isfinite(a)):
            continue
        candidate = HawkesFit(mu, a, beta, float(-result.fun), counts,
                             bool(result.success))
        if best is None or candidate.loglik > best.loglik:
            best = candidate
    return best


def finite_horizon_integral(fit, horizon):
    """Direct kernel integral from zero to H, preserving target/source matrix axes."""
    if fit is None:
        return None
    h = max(float(horizon), 0.0)
    return fit.excitation * (-np.expm1(-fit.beta * h))


def conditional_intensity_samples(fit, times, kinds, duration, *, step=60.0):
    """Evaluate fitted intensity immediately before regular time-grid samples."""
    if fit is None:
        return None, None
    t=np.asarray(times,dtype=float); k=np.asarray(kinds,dtype=int)
    grid=np.arange(0.0,float(duration),float(step))
    state=np.zeros(len(fit.baseline),dtype=float)
    intensity=np.empty((len(grid),len(fit.baseline)),dtype=float)
    cursor=0; prev=0.0; beta=fit.beta
    for i,now in enumerate(grid):
        while cursor<len(t) and t[cursor]<now:
            event_time=t[cursor]
            state*=np.exp(-beta*(event_time-prev))
            state[k[cursor]]+=1.0
            prev=event_time; cursor+=1
        state*=np.exp(-beta*(now-prev)); prev=now
        intensity[i]=fit.baseline+beta*(fit.excitation@state)
    return grid,intensity


def conditional_source_contributions(fit,times,kinds,duration,*,step=60.0):
    """Return regular-grid target-by-source excitation contributions."""
    if fit is None: return None,None
    t=np.asarray(times,dtype=float); k=np.asarray(kinds,dtype=int)
    grid=np.arange(0.0,float(duration),float(step)); d=len(fit.baseline)
    state=np.zeros(d,dtype=float); contrib=np.empty((len(grid),d,d),dtype=float)
    cursor=0; prev=0.0; beta=fit.beta
    for i,now in enumerate(grid):
        while cursor<len(t) and t[cursor]<now:
            event_time=t[cursor]; state*=np.exp(-beta*(event_time-prev))
            state[k[cursor]]+=1.0; prev=event_time; cursor+=1
        state*=np.exp(-beta*(now-prev)); prev=now
        contrib[i]=fit.excitation*state[None,:]*beta
    return grid,contrib

