"""统一配置；数据准备与训练共享路径，训练不修改原始数据。"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    root: Path = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk')
    prepared_dir: Path = Path('prepared')
    signal_file: str = 'signal.bin'
    dates_file: str = 'factor_trade_dates.npy'
    ticks_file: str = 'stock_tick.npy'
    names_file: str = 'factor_name.npy'
    label_file: str = 'vwap_ret.bin'
    industry_file: str = 'industry_aligned.bin'
    universe_file: str = ''  # 可选，原始因子轴 [T,N] bool .npy
    state_dir: Path = Path('market_state')
    state_lag: int = 1
    horizon: int = 1  # VWAP 持有期，信号后首日成交
    lookback: int = 20
    train_end: str = '2020-12-31'
    valid_end: str = '2021-12-31'
    test_end: str = '2024-12-31'

    @property
    def prepared_path(self):
        return Path(self.root) / self.prepared_dir

    @property
    def state_path(self):
        return Path(self.root) / self.state_dir


@dataclass
class ModelConfig:
    hidden: int = 128
    heads: int = 4
    layers: int = 2
    gat_layers: int = 1
    dropout: float = .1
    moe_static: bool = False


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 6
    accum: int = 4
    loss: str = 'pairwise'
    pairs: int = 16384
    return_scale: float = 100.
    huber_delta: float = 1.
    amp: bool = True
    prefetch: bool = True  # 单后台线程，最多预取一个交易日
    shuffle_block: int = 32  # 块间及块内随机；1 为全局随机
    seed: int = 42
    device: str = 'auto'
    output: Path = Path(__file__).resolve().parent / 'outputs'


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
