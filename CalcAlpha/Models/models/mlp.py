"""Single-day full-factor MLP using the shared panel loader."""
from torch import nn


class MLP(nn.Module):
    def __init__(self, dims, cfg):
        super().__init__()
        self.pv_proj = nn.Linear(dims['pv'], cfg.hidden, bias=False)
        self.fund_proj = nn.Linear(dims['fund'], cfg.hidden)
        layers = []
        for i in range(cfg.layers):
            if i:
                layers.append(nn.Linear(cfg.hidden, cfg.hidden))
            layers.extend((nn.GELU(), nn.Dropout(cfg.dropout)))
        layers.append(nn.Linear(cfg.hidden, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        h = self.pv_proj(x['pv']) + self.fund_proj(x['fund'])
        return self.head(h).squeeze(-1)
