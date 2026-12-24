"""Transformer + industry GAT with market-state FiLM conditioning."""
import torch
from torch import nn
from .hybrid import Hybrid


class HybridFiLM(Hybrid):
    def __init__(self, dims, cfg):
        super().__init__(dims, cfg, 'base')
        d, s = cfg.hidden, dims['state']
        self.condition = nn.Sequential(nn.Linear(s, d), nn.GELU(), nn.Linear(d, 4*d))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)

    def forward(self, x):
        a, b = self.encode(x)
        g1, b1, g2, b2 = self.condition(x['state']).chunk(4, -1)
        a = (1+g1)*a + b1
        b = ((1+g2)*b + b2).masked_fill(~x['fund_valid'][:, None], 0.)
        return self.head(torch.cat((a, b), -1)).squeeze(-1)
