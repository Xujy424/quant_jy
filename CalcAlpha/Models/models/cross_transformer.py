"""个股时序 Transformer：量价为查询，基本面历史为交叉注意力 K/V。"""
import torch
from torch import nn


class CrossTransformer(nn.Module):
    def __init__(self, dims, cfg):
        super().__init__()
        self.pv_proj = nn.Linear(dims['pv'], cfg.hidden)
        self.fund_proj = nn.Linear(dims['fund'], cfg.hidden)
        self.pos = nn.Parameter(torch.empty(1, cfg.lookback, cfg.hidden))
        nn.init.normal_(self.pos, std=.02)
        layer = nn.TransformerDecoderLayer(
            cfg.hidden, cfg.heads, 2*cfg.hidden, cfg.dropout,
            activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, cfg.layers, norm=nn.LayerNorm(cfg.hidden))
        self.head = nn.Sequential(nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(),
                                  nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, 1))

    def tokens(self, values, valid, projection):
        if values.ndim == 2:
            values, valid = values.unsqueeze(1), valid.unsqueeze(1)
        padding = ~valid
        h = (projection(values) + self.pos[:, :values.shape[1]]).masked_fill(padding[..., None], 0.)
        # 整段缺失时留一个零 token，避免注意力的全部 K/V 被遮蔽。
        safe = padding.clone()
        safe[:, -1] &= ~padding.all(dim=1)
        return h, safe

    def forward(self, x):
        q, q_padding = self.tokens(x['pv'], x['pv_valid'], self.pv_proj)
        kv, kv_padding = self.tokens(x['fund'], x['fund_valid'], self.fund_proj)
        h = self.decoder(q, kv, tgt_key_padding_mask=q_padding,
                         memory_key_padding_mask=kv_padding)
        order = torch.arange(1, h.shape[1]+1, device=h.device)
        last = ((~q_padding)*order).argmax(dim=1)
        return self.head(h[torch.arange(len(h), device=h.device), last]).squeeze(-1)
