"""当日因子合成基准：Linear / 单隐层 MLP。"""
import torch
from torch import nn


class Linear(nn.Module):
    def __init__(self, dims, cfg):
        super().__init__()
        self.net = nn.Linear(dims['pv'] + dims['fund'], 1)

    def forward(self, x):
        return self.net(torch.cat((x['pv'], x['fund']), -1)).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, dims, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dims['pv'] + dims['fund'], cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 1),
        )

    def forward(self, x):
        return self.net(torch.cat((x['pv'], x['fund']), -1)).squeeze(-1)
