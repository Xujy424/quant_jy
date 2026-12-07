"""模型注册；训练框架不依赖具体模型实现。"""
from dataclasses import replace
from . import model_base, model_concat, model_film, model_moe

MODELS = {'base':model_base.Model, 'concat':model_concat.Model,
          'film':model_film.Model, 'moe':model_moe.Model,
          'moe_static':model_moe.Model}


def build_model(name,dims,lookback,cfg):
    return MODELS[name](dims,lookback,replace(cfg,moe_static=name=='moe_static'))
