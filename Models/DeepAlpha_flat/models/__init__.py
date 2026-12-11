"""模型及取数声明；新增模型只需定义其窗口、掩码与 forward(x)。"""
from .hybrid import Hybrid, prepare_hybrid_input
from .gru import ResidualGRU


def input_spec(name, lookback):
    if name in ('gru_base', 'gru_state'):
        windows = {'pv': lookback, 'fund': lookback}
        if name == 'gru_state':
            windows['state'] = lookback
        return dict(windows=windows, masks=('pv', 'fund'), padding=('pv', 'fund'))
    if name not in ('base', 'concat', 'film', 'moe', 'moe_static'):
        raise ValueError(f'未知模型: {name}')
    windows = {'pv': lookback, 'fund': 1, 'industry': 1}
    if name in ('concat', 'film', 'moe'):
        windows['state'] = 1
    return dict(windows=windows, masks=('pv', 'fund'), padding=('pv',), cpu_features=('industry',), prepare_input=prepare_hybrid_input)


def build_model(name, dims, cfg):
    if name in ('gru_base', 'gru_state'):
        return ResidualGRU((dims['pv'], dims['fund'], dims.get('state', 0)),
                           cfg.hidden, cfg.layers, cfg.dropout)
    return Hybrid(dims, cfg, name)
