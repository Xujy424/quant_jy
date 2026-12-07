"""无市场状态的双分支基准模型。"""
import torch
from torch import nn
from .backbone import Backbone,head


class Model(nn.Module):
    def __init__(self,dims,lookback,cfg):
        super().__init__(); p,f,_=dims
        self.backbone=Backbone(p,f,lookback,cfg); self.head=head(2*cfg.hidden,cfg)

    def forward(self,x_pv,x_fund,industry,padding,fund_valid,state=None):
        h=self.backbone(x_pv,x_fund,industry,padding,fund_valid)
        return self.head(torch.cat(h,dim=-1)).squeeze(-1)
