"""可选：统一运行多个独立模型，共享每日统计量和验证/预测计算。"""
if __package__:
    from .linear_weight_core import calculate_weights
    from . import lasso_weight, ridge_weight, elastic_net_weight
else:
    from linear_weight_core import calculate_weights
    import lasso_weight
    import ridge_weight
    import elastic_net_weight


if __name__ == '__main__':
    calculate_weights([
        lasso_weight.build_model(),
        ridge_weight.build_model(),
        elastic_net_weight.build_model(),
    ])
