"""三专家分域 MoE：价量、基本面、交互。支持固定权重的容量对照。"""
import torch
from torch import nn
from .backbone import Backbone,head


class Model(nn.Module):
    def __init__(self,dims,lookback,cfg):
        super().__init__(); p,f,s=dims; d=cfg.hidden
        self.backbone=Backbone(p,f,lookback,cfg)
        self.experts=nn.ModuleList([head(d,cfg),head(d,cfg),head(2*d,cfg)])
        self.static=cfg.moe_static
        if self.static: self.logits=nn.Parameter(torch.zeros(3))
        else: self.gate=nn.Sequential(nn.Linear(s,d),nn.GELU(),nn.Linear(d,3))

    def weights(self,state):
        return (self.logits if self.static else self.gate(state)).softmax(dim=-1)

    def forward(self,x_pv,x_fund,industry,padding,fund_valid,state=None):
        a,b=self.backbone(x_pv,x_fund,industry,padding,fund_valid)
        preds=torch.cat([m(h) for m,h in zip(self.experts,(a,b,torch.cat((a,b),dim=-1)))],dim=-1)
        w=self.weights(state)
        # 基本面完全缺失时，不将纯基本面专家当作有效预测；重新归一权重。
        w=w.expand_as(preds)*torch.stack((torch.ones_like(fund_valid),fund_valid,torch.ones_like(fund_valid)),dim=-1)
        return (preds*w).sum(-1)/w.sum(-1).clamp_min(1e-8)
