"""Ridge：每日等权 MSE + L2 正则。"""
if __package__:
    from .linear_weight_core import model_spec, calculate_weights
else:
    from linear_weight_core import model_spec, calculate_weights


def fit_model(G, g, spectrum, alpha, initial, max_iter, tol):
    """min 0.5*w'Gw - g'w + alpha*||w||_2²/2；复用公共特征分解。"""
    ev, V = spectrum
    return V @ ((V.T @ g)/(ev+alpha)), True


def build_model(alpha=.1, alpha_grid=None, name='sjk_ridge'):
    return model_spec(name, fit_model, alpha, alpha_grid, l1_ratio=0.)


def calculate_weight(alpha=.1, alpha_grid=None, name='sjk_ridge', **kwargs):
    return calculate_weights([build_model(alpha, alpha_grid, name)], **kwargs)[name]


if __name__ == '__main__':
    calculate_weight()
