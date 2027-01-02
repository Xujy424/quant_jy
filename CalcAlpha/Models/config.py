"""实验配置：选择时间划分及损失，统一运行 main.py。"""
from dataclasses import dataclass, field
from pathlib import Path
from numbers import Real
from math import isfinite

ROOT = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk')


@dataclass
class FixedSplit:
    start: str | None = None
    train_end: str = '2022-12-31'
    valid_end: str = '2023-12-31'
    test_end: str = '2024-12-31'
    mode: str = field(default='fixed', init=False)


@dataclass
class RollingSplit:
    first_test: str = '2021-01-01'
    test_end: str = '2024-12-31'
    train_days: int = 504
    valid_days: int = 42
    test_days: int = 21
    mode: str = field(default='rolling', init=False)

    def __post_init__(self):
        """交易日长度必须为正整数；允许 126.0，拒绝 126.5 等小数。"""
        for name in ('train_days', 'valid_days', 'test_days'):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not isfinite(value) or value < 1 or value != int(value)):
                raise ValueError(f'{name} 必须是正整数交易日数，实际为 {value!r}')
            setattr(self, name, int(value))


@dataclass
class Config:
    # 数据与实验
    data_dir: Path = ROOT / 'transformer_gat_marketstate_prepared'
    output: Path = Path(__file__).resolve().parent / 'outputs'
    models: tuple = ('film',)   # 'base', 'concat', 'film', 'moe', 'gru_base', 'gru_state', 'mlp'
    horizon: int = 1
    label_variant: str = 'zscore'  # zscore / mad / asinh / yeojohnson
    save: bool = True  # 将拼接后的样本外预测写入 factor_pool
    lookback: int = 120
    split: FixedSplit | RollingSplit = field(default_factory=RollingSplit)
    # 滚动模式：将上一行的 FixedSplit 改为 RollingSplit

    # 模型
    hidden: int = 64
    heads: int = 4
    layers: int = 3
    gat_layers: int = 1
    dropout: float = .5
    costtrace_chunk_size: int = 512  # 每块股票×历史日期的目标数量；减小可降低峰值显存
    costtrace_cache_events: bool = True  # 复用累积块内及固定权重推理时的事件编码

    # 优化目标：普通损失名称，或 model（模型自定义损失）
    loss: str | dict = 'ccc'
    loss_params: dict = field(default_factory=dict)

    # LightGBM 原生参数（树数、早停轮数独立于神经网络）
    lgb_params: dict = field(default_factory=dict)

    # 优化器与学习率调度（仅 PyTorch 模型）
    optimizer: str = 'adamw'
    scheduler: str | None = None  # None：固定学习率  'plateau'
    scheduler_params: dict = field(default_factory=lambda: dict(
        factor=.5, patience=2, threshold=1e-5,
        threshold_mode='abs', min_lr=1e-6,
    ))

    # 训练
    epochs: int = 50
    patience: int = 6
    lr: float = 1e-4
    weight_decay: float = 0.05
    accum: int = 4
    seed: int = 42
    device: str = 'auto'
    cpu_threads: int = 4  # Shared process CPU operator threads
    amp: bool = True

    # 读数
    block_size: int = 64
    gpu_cache: bool = True
    prefetch: bool = True
