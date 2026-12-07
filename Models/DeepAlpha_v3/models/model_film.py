"""分别调制价量与基本面隐层；零初始化保证初始调制为恒等映射。"""
import torch
from torch import nn
from .backbone import Backbone,head


class Model(nn.Module):
    def __init__(self,dims,lookback,cfg):
        super().__init__(); p,f,s=dims; d=cfg.hidden
        self.backbone=Backbone(p,f,lookback,cfg); self.head=head(2*d,cfg)
        self.condition=nn.Sequential(nn.Linear(s,d),nn.GELU(),nn.Linear(d,4*d))
        nn.init.zeros_(self.condition[-1].weight); nn.init.zeros_(self.condition[-1].bias)

    def forward(self,x_pv,x_fund,industry,padding,fund_valid,state=None):
        a,b=self.backbone(x_pv,x_fund,industry,padding,fund_valid)
        g1,b1,g2,b2=self.condition(state).chunk(4,dim=-1)
        a=(1+g1)*a+b1
        b=((1+g2)*b+b2).masked_fill(~fund_valid[:,None],0.)
        return self.head(torch.cat((a,b),dim=-1)).squeeze(-1)
