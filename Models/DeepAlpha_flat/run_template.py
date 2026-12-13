"""实验运行模板：修改下方参数，命令行可指定一个或多个模型。"""
import sys
from pathlib import Path
from config import Config, FixedSplit, RollingSplit
from main import run

# 每次改变损失、参数、时间区间或种子，使用新的实验名。
EXPERIMENT = 'ccc_h5_l60_seed42_v1'
MODELS = ('base', 'concat', 'film', 'moe')


def make_config(models=MODELS):
    return Config(
        output=Path(__file__).resolve().parent / 'outputs' / EXPERIMENT,
        models=tuple(models),
        horizon=5,
        lookback=60,
        # 固定划分：2016-2022 / 2023 / 2024；端点包含当日。
        split=FixedSplit(start='2016-01-01', train_end='2022-12-31',
                         valid_end='2023-12-31', test_end='2024-12-31'),
        # 滚动时用下面一行替代上面的 split：
        # split=RollingSplit(first_test='2021-01-01', test_end='2024-12-31',
        #                    train_days=1008, valid_days=63, test_days=63),
        hidden=128, heads=4, layers=2, gat_layers=1, dropout=.1,
        loss='ccc', loss_params={},
        epochs=50, patience=6, lr=3e-4, weight_decay=1e-4, accum=4,
        seed=42, device='cuda:0', amp=True,
        block_size=32, gpu_cache=True, prefetch=True,
    )


if __name__ == '__main__':
    run(make_config(sys.argv[1:] or MODELS))
