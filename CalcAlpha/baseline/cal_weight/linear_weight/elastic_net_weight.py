"""Elastic Net：每日等权 MSE + L1/L2 混合正则。"""
from functools import partial

if __package__:
    from .linear_weight_core import model_spec, calculate_weights
    from .linear_weight_math import fista, soft_threshold, l1_kkt
else:
    from linear_weight_core import model_spec, calculate_weights
    from linear_weight_math import fista, soft_threshold, l1_kkt


def fit_model(G, g, spectrum, alpha, initial, max_iter, tol, l1_ratio=.2):
    """min 0.5*w'Gw - g'w + l1*||w||_1 + l2*||w||_2²/2。"""
    ev, _ = spectrum
    l1, l2 = alpha*l1_ratio, alpha*(1-l1_ratio)
    def gradient(w):
        return G @ w - g + l2*w
    def prox(z, step):
        return soft_threshold(z, step*l1)
    def residual(w, grad):
        return l1_kkt(w, grad, l1)
    return fista(gradient, prox, residual, ev[-1]+l2, initial, max_iter, tol)


def build_model(alpha=.001, alpha_grid=None, l1_ratio=.2, name='sjk_elastic_net'):
    if not 0 < l1_ratio < 1:
        raise ValueError('Elastic Net 的 l1_ratio 必须在 (0,1) 内')
    solver = partial(fit_model, l1_ratio=l1_ratio)
    return model_spec(name, solver, alpha, alpha_grid, l1_ratio=l1_ratio)


def calculate_weight(alpha=.001, alpha_grid=None, l1_ratio=.2,
                     name='sjk_elastic_net', **kwargs):
    spec = build_model(alpha, alpha_grid, l1_ratio, name)
    return calculate_weights([spec], **kwargs)[name]


if __name__ == '__main__':
    calculate_weight()
