"""模型及取数声明；新增模型只需定义其窗口、掩码与 forward(x)。"""
from .hybrid import Hybrid
from .gru import ResidualGRU
from .mlp import MLP
from .hybrid_film import HybridFiLM
from .hybrid_moe import HybridMoE
from .cross_transformer import CrossTransformer
from .costtrace_vlevel import CostTraceVLevel


def input_spec(name, lookback):
    if name == 'costtrace_vlevel':
        return dict(windows={name: 1 for name in ('close', 'volume', 'amount', 'low', 'high', 'turnover', 'adjusting_factor', 'adjusting_const', 'minute_price', 'minute_volume', 'minute_amount')})
    if name == 'cross_transformer':
        return dict(windows={'pv': lookback, 'fund': lookback},
                    masks={'pv': lookback, 'fund': lookback})
    if name in ('linear', 'mlp', 'lasso', 'lightgbm'):
        return dict(windows={'pv': 1, 'fund': 1})
    if name in ('gru_base', 'gru_state'):
        windows = {'pv': lookback, 'fund': lookback}
        if name == 'gru_state':
            windows['state'] = lookback
        return dict(windows=windows, masks={'pv_fund': lookback})
    if name not in ('base', 'concat', 'film', 'moe', 'moe_static'):
        raise ValueError(f'未知模型: {name}')
    windows = {'pv': lookback, 'fund': 1, 'industry_fund_groups': 1}
    if name in ('concat', 'film', 'moe'):
        windows['state'] = 1
    return dict(windows=windows, masks={'pv': lookback, 'fund': 1})


def build_model(name, dims, cfg):
    if name == 'costtrace_vlevel':
        return CostTraceVLevel(cfg)
    if name == 'cross_transformer':
        return CrossTransformer(dims, cfg)
    if name == 'mlp':
        return MLP(dims, cfg)
    if name in ('gru_base', 'gru_state'):
        return ResidualGRU((dims['pv'], dims['fund'], dims.get('state', 0)),
                           cfg.hidden, cfg.layers, cfg.dropout)
    if name == 'film':
        return HybridFiLM(dims, cfg)
    if name in ('moe', 'moe_static'):
        return HybridMoE(dims, cfg, name)
    return Hybrid(dims, cfg, name)
