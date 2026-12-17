"""纯残差 GRU，个股全因子时序，可选市场状态。"""
import torch
from torch import nn


class ResidualGRU(nn.Module):
    def __init__(self, dims, hidden=128, layers=2, dropout=.1):
        super().__init__()
        p, f, s = dims
        # 分块线性投影之和等价于拼接全特征后做一次 Linear，避免复制大输入张量。
        self.pv_proj = nn.Linear(p, hidden, bias=False)
        self.fund_proj = nn.Linear(f, hidden)
        self.input_norm = nn.LayerNorm(hidden)
        self.grus = nn.ModuleList(nn.GRU(hidden, hidden, batch_first=True) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        # 相同 seed 时公共参数初始化一致；状态分支初始为零，便于控制变量。
        self.state_proj = nn.Linear(s, hidden, bias=False) if s else None
        if self.state_proj is not None:
            nn.init.zeros_(self.state_proj.weight)

    def forward(self, x):
        x_pv, x_fund = x['pv'], x['fund']
        valid = x['pv_fund_valid']
        padding = ~(valid.unsqueeze(1) if valid.ndim == 1 else valid)
        if x_pv.ndim == 2:
            x_pv, x_fund = x_pv.unsqueeze(1), x_fund.unsqueeze(1)
        h = self.pv_proj(x_pv) + self.fund_proj(x_fund)
        if self.state_proj is not None:
            state = x['state']
            if state.ndim == 1:
                state = state.unsqueeze(0)
            h = h + self.state_proj(state).unsqueeze(0)
        h = self.input_norm(h)
        # 将有效时间步稳定移至前面，保留时间顺序；单向 GRU 的有效输出不受右侧填充影响。
        # 只搬运低维隐层，不搬运高维原始特征，不进行 CPU lengths 同步。
        order = torch.argsort(padding.to(torch.int32), dim=1, stable=True)
        h = h.gather(1, order.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        lengths = (~padding).sum(dim=1)
        for gru, norm in zip(self.grus, self.norms):
            z, _ = gru(h.contiguous())
            h = norm(h + self.drop(z))
        last = h[torch.arange(h.size(0), device=h.device), (lengths - 1).clamp_min(0)]
        last = last.masked_fill(lengths[:, None] == 0, 0.)
        return self.head(last).squeeze(-1)


