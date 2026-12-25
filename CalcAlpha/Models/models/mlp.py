"""Single-day full-factor MLP using the shared panel loader."""
from torch import nn
import torch


class MLP(nn.Module):
    def __init__(self, dims, cfg):
        super().__init__()

        layers = []
        input_dim = dims['pv'] + dims['fund']

        for i in range(cfg.layers):
            layers.extend((
                nn.Linear(input_dim if i == 0 else cfg.hidden, cfg.hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            ))

        layers.append(nn.Linear(
            cfg.hidden if cfg.layers else input_dim, 1
        ))

        self.head = nn.Sequential(*layers)

    def forward(self, x):
        h = torch.cat((x['pv'], x['fund']), dim=-1)
        return self.head(h).squeeze(-1)
