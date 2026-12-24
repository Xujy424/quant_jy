"""Transformer + industry GAT with three gated experts."""
import torch
from torch import nn
from .hybrid import Hybrid, TemporalEncoder, IndustryGAT, head


class HybridMoE(Hybrid):
    def __init__(self, dims, cfg, mode='moe'):
        nn.Module.__init__(self)
        self.mode = mode
        d, s = cfg.hidden, dims.get('state', 0)
        self.temporal = TemporalEncoder(dims['pv'], cfg.lookback, cfg)
        self.gat = IndustryGAT(dims['fund'], cfg)
        self.experts = nn.ModuleList([head(d, cfg), head(d, cfg), head(2*d, cfg)])
        if mode == 'moe_static':
            self.logits = nn.Parameter(torch.zeros(3))
        else:
            self.gate = nn.Sequential(nn.Linear(s, d), nn.GELU(), nn.Linear(d, 3))

    def gate_weights(self, x):
        if self.mode == 'moe_static':
            return self.logits.softmax(-1)
        return self.gate(x['state']).softmax(-1)

    def forward(self, x):
        a, b = self.encode(x)
        h = torch.cat((a, b), -1)
        preds = torch.cat([m(z) for m, z in zip(self.experts, (a, b, h))], -1)
        w = self.gate_weights(x).expand_as(preds)
        valid = x['fund_valid']
        w = w * torch.stack((torch.ones_like(valid), valid, torch.ones_like(valid)), -1)
        return (preds*w).sum(-1) / w.sum(-1).clamp_min(1e-8)
