"""共享 Transformer + 行业 GAT，按模式选择融合头。"""
import torch
from torch import nn
import torch.nn.functional as F


class TemporalEncoder(nn.Module):
    def __init__(self, dim, lookback, cfg):
        super().__init__()
        d = cfg.hidden
        self.proj = nn.Linear(dim, d)
        self.pos = nn.Parameter(torch.empty(1, lookback, d))
        nn.init.normal_(self.pos, std=.02)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, 2*d, cfg.dropout,
                                           batch_first=True, norm_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, padding):
        h = self.proj(x) + self.pos[:, :x.shape[1]]
        # 无量价历史的股票仍可通过基本面分支预测；避免全遮罩注意力。
        missing = padding.all(dim=1)
        safe = padding.clone()
        safe[:, -1] &= ~missing
        h = self.encoder(h, src_key_padding_mask=safe)
        last = (~safe).long() * torch.arange(1, x.shape[1]+1, device=x.device)
        idx = last.argmax(dim=1)
        return self.norm(h[torch.arange(len(h), device=x.device), idx]).masked_fill(missing[:, None], 0.)


class IndustryAttention(nn.Module):
    """同行业完全连接图的多头点积注意力，不构造全市场 N×N 矩阵。"""
    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden
        self.heads, self.dropout = cfg.heads, cfg.dropout
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, h, groups):
        n, d = h.shape
        k = self.heads
        q, key, v = self.qkv(h).reshape(n, 3, k, d//k).unbind(1)
        # 未知行业及缺失基本面的节点仅保留自连接。
        z = v.clone()
        for ix in groups:
            if ix.numel() < 2:
                continue
            a, b, c = (u[ix].transpose(0, 1).unsqueeze(0) for u in (q, key, v))
            attn = F.scaled_dot_product_attention(a, b, c, dropout_p=self.dropout if self.training else 0.)
            z[ix] = attn.squeeze(0).transpose(0, 1).to(z.dtype)
        return self.norm(h + self.drop(self.out(z.reshape(n, d))))


class IndustryGAT(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim, cfg.hidden), nn.GELU(), nn.LayerNorm(cfg.hidden))
        self.layers = nn.ModuleList(IndustryAttention(cfg) for _ in range(cfg.gat_layers))

    def forward(self, x, industry, fund_valid):
        h = self.proj(x)
        for layer in self.layers:
            h = layer(h, industry)
        return h.masked_fill(~fund_valid[:, None], 0.)


def head(in_dim, cfg):
    return nn.Sequential(nn.Linear(in_dim, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, 1))


class Hybrid(nn.Module):
    def __init__(self, dims, cfg, mode):
        super().__init__()
        self.mode = mode
        d, s = cfg.hidden, dims.get('state', 0)
        self.temporal = TemporalEncoder(dims['pv'], cfg.lookback, cfg)
        self.gat = IndustryGAT(dims['fund'], cfg)
        self.head = head(2*d + (s if mode == 'concat' else 0), cfg)

    def encode(self, x):
        pv = x['pv']
        if pv.ndim == 2:
            pv = pv.unsqueeze(1)
        valid = x['pv_valid']
        padding = ~(valid.unsqueeze(1) if valid.ndim == 1 else valid)
        return (self.temporal(pv, padding),
                self.gat(x['fund'], x['industry_fund_groups'], x['fund_valid']))

    def forward(self, x):
        a, b = self.encode(x)
        if self.mode == 'concat':
            return self.head(torch.cat((a, b, x['state'].expand(len(a), -1)), -1)).squeeze(-1)
        return self.head(torch.cat((a, b), -1)).squeeze(-1)
