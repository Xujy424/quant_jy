"""实验配置：修改此处，直接运行 main.py 或 main_rolling.py。"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk')


@dataclass
class Config:
    data_dir: Path = ROOT / 'prepared_flat_compact'
    output: Path = Path(__file__).resolve().parent / 'outputs'
    models: tuple = ('base', 'concat', 'film', 'moe', 'gru_base', 'gru_state')
    horizon: int = 5
    lookback: int = 60
    # 固定划分（日期均为包含端点的交易日上界）
    train_end: str = '2022-12-31'
    valid_end: str = '2023-12-31'
    test_end: str = '2024-12-31'
    # 滚动划分：交易日数；测试块不重叠，最后一块可不足 test_days
    rolling_first_test: str = '2021-01-01'
    train_days: int = 1008
    valid_days: int = 63
    test_days: int = 63
    # 模型
    hidden: int = 128
    heads: int = 4
    layers: int = 2
    gat_layers: int = 1
    dropout: float = .1
    # 训练（标签已截面标准化，不再乘100）
    loss: str = 'ccc'
    return_scale: float = 1.
    huber_delta: float = 1.
    pairs: int = 16384
    epochs: int = 50
    patience: int = 6
    lr: float = 3e-4
    weight_decay: float = 1e-4
    accum: int = 4
    seed: int = 42
    device: str = 'auto'
    amp: bool = True
    block_size: int = 32
    gpu_cache: bool = True
    prefetch: bool = True
