"""Lasso：每日等权 MSE + L1 正则。"""
if __package__:
    from .backbone import model_spec, calculate_weights
    from .math_utils import fista, soft_threshold, l1_kkt
else:
    from backbone import model_spec, calculate_weights
    from math_utils import fista, soft_threshold, l1_kkt


def fit_model(G, g, spectrum, alpha, initial, max_iter, tol):
    """min 0.5*w'Gw - g'w + alpha*||w||_1。"""
    ev, _ = spectrum
    def gradient(w):
        return G @ w - g
    def prox(z, step):
        return soft_threshold(z, step*alpha)
    def residual(w, grad):
        return l1_kkt(w, grad, alpha)
    return fista(gradient, prox, residual, ev[-1], initial, max_iter, tol)


def build_model(alpha=0.0, alpha_grid=None, name='sjk_lasso'):  # 1e-07
    return model_spec(
        name, fit_model, 
        alpha, alpha_grid, 
        l1_ratio=1.
    )


def calculate_weight(alpha=0.0, alpha_grid=None, name='sjk_lasso', **kwargs):
    return calculate_weights(
        [build_model(alpha, alpha_grid, name)], 
        **kwargs
    )[name]


if __name__ == '__main__':
    calculate_weight()
