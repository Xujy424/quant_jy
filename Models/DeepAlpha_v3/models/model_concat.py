"""市场状态直接拼接；非线性预测头学习状态与个股特征交互。"""
import torch
from torch import nn
from .backbone import Backbone,head


class Model(nn.Module):
    def __init__(self,dims,lookback,cfg):
        super().__init__(); p,f,s=dims
        self.backbone=Backbone(p,f,lookback,cfg); self.head=head(2*cfg.hidden+s,cfg)

    def forward(self,x_pv,x_fund,industry,padding,fund_valid,state=None):
        a,b=self.backbone(x_pv,x_fund,industry,padding,fund_valid)
        return self.head(torch.cat((a,b,state.expand(a.size(0),-1)),dim=-1)).squeeze(-1)
