"""共享 Transformer + 行业 GAT，按模式选择融合头。"""
import numpy as np
import torch
from torch import nn
from .backbone import Backbone, head


def prepare_hybrid_input(x):
    """模型专属CPU图组织：仅同行业且基本面有效的节点参与行业注意力。"""
    ind, valid = x['industry'].numpy(), x['fund_valid'].numpy()
    eligible = (ind >= 0) & valid
    x['industry_groups'] = tuple(torch.from_numpy(np.flatnonzero(eligible & (ind == g)))
                                 for g in np.unique(ind[eligible]))
    return x


class Hybrid(nn.Module):
    def __init__(self, dims, cfg, mode):
        super().__init__()
        self.mode = mode
        d, s = cfg.hidden, dims.get('state', 0)
        self.backbone = Backbone(dims['pv'], dims['fund'], cfg.lookback, cfg)
        if mode.startswith('moe'):
            self.experts = nn.ModuleList([head(d, cfg), head(d, cfg), head(2*d, cfg)])
            if mode == 'moe_static':
                self.logits = nn.Parameter(torch.zeros(3))
            else:
                self.gate = nn.Sequential(nn.Linear(s, d), nn.GELU(), nn.Linear(d, 3))
        else:
            self.head = head(2*d + (s if mode == 'concat' else 0), cfg)
            if mode == 'film':
                self.condition = nn.Sequential(nn.Linear(s, d), nn.GELU(), nn.Linear(d, 4*d))
                nn.init.zeros_(self.condition[-1].weight)
                nn.init.zeros_(self.condition[-1].bias)

    def gate_weights(self, x):
        if self.mode == 'moe_static':
            return self.logits.softmax(-1)
        if self.mode == 'moe':
            return self.gate(x['state']).softmax(-1)
        return None

    def forward(self, x):
        pv = x['pv']
        if pv.ndim == 2:
            pv = pv.unsqueeze(1)
        a, b = self.backbone(pv, x['fund'], x['industry_groups'], x['padding'], x['fund_valid'])
        if self.mode == 'concat':
            return self.head(torch.cat((a, b, x['state'].expand(len(a), -1)), -1)).squeeze(-1)
        if self.mode == 'film':
            g1, b1, g2, b2 = self.condition(x['state']).chunk(4, -1)
            a = (1+g1)*a + b1
            b = ((1+g2)*b + b2).masked_fill(~x['fund_valid'][:, None], 0.)
        h = torch.cat((a, b), -1)
        if self.mode.startswith('moe'):
            preds = torch.cat([m(z) for m, z in zip(self.experts, (a, b, h))], -1)
            w = self.gate_weights(x).expand_as(preds)
            valid = x['fund_valid']
            w = w * torch.stack((torch.ones_like(valid), valid, torch.ones_like(valid)), -1)
            return (preds*w).sum(-1) / w.sum(-1).clamp_min(1e-8)
        return self.head(h).squeeze(-1)
