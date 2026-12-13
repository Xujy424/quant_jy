"""统一实验运行模板：修改实验参数，命令行指定模型。"""
import sys
from pathlib import Path
from config import Config, FixedSplit, RollingSplit
from main import run

# 实验名称：修改参数后同步更新，避免覆盖历史结果。
EXPERIMENT = 'mae_h5_l120_hidden64_scheduler_v1'

MODELS = (
    'linear', 'mlp', 'lasso', 'lightgbm',
    'gru_base', 'gru_state',
    'base', 'concat', 'film', 'moe',
)


def make_config(models=MODELS):
    return Config(
        # 实验输出
        output=Path(__file__).resolve().parent / 'outputs' / EXPERIMENT,
        models=tuple(models),

        # 数据参数
        horizon=5,
        lookback=120,

        # 固定划分
        split=FixedSplit(
            start='2016-01-01',
            train_end='2022-12-31',
            valid_end='2023-12-31',
            test_end='2024-12-31',
        ),

        # 滚动划分
        # split=RollingSplit(
        #     first_test='2024-01-01',
        #     test_end='2024-12-31',
        #     train_days=756,
        #     valid_days=63,
        #     test_days=21,
        # ),

        # 模型结构
        hidden=64,
        heads=4,
        layers=2,
        gat_layers=1,
        dropout=.3,

        # 损失函数
        loss='mae',
        loss_params={},

        # 优化器
        optimizer='adamw',
        lr=1e-4,
        weight_decay=1e-3,

        # 学习率调度
        scheduler='plateau',
        scheduler_params=dict(
            factor=.5,
            patience=2,
            threshold=1e-5,
            threshold_mode='abs',
            min_lr=1e-6,
        ),

        # 训练控制
        epochs=50,
        patience=10,
        accum=16,
        seed=42,

        # 计算设备
        device='cuda:0',
        amp=True,

        # 数据加载
        block_size=32,
        gpu_cache=True,
        prefetch=True,
    )


if __name__ == '__main__':
    run(make_config(sys.argv[1:] or MODELS))