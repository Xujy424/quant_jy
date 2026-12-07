"""集中管理数据路径、模型及训练参数。"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    root: Path = Path(r'/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk/')
    signal_file: str = 'signal.bin'
    dates_file: str = 'factor_trade_dates.npy'
    ticks_file: str = 'stock_tick.npy'
    names_file: str = 'factor_name.npy'
    industry_file: str = 'industry_aligned.bin'  # [T,N] int32，未知行业为 -1
    circ_mv_file: str = 'circ_mv.bin'  # 可选，必须已对齐因子轴
    circ_mv_dtype: str = '<f8'  # 按实际文件精度配置
    universe_file: str = ''  # 可选 [T,N] bool，信号日可知的股票池
    state_dir: Path = Path('market_state')  # 相对于 root；绝对路径可显式覆盖
    label_file: str = 'vwap_ret.bin'

    @property
    def state_path(self) -> Path:
        return Path(self.root) / self.state_dir
    state_lag: int = 1  # 默认保守使用上一交易日的市场状态
    lookback: int = 20
    horizon: int = 1  # 固定单日标签
    execution_lag: int = 1  # 固定 T+1 执行
    cross_section_zscore: bool = True
    clip: float = 5.0
    train_end: str = '2020-12-31'
    valid_end: str = '2021-12-31'
    test_end: str = '2024-12-31'


@dataclass
class ModelConfig:
    hidden: int = 128
    heads: int = 4
    layers: int = 2
    gat_layers: int = 1
    dropout: float = 0.1
    moe_static: bool = False  # 静态专家权重对照，不改变专家容量


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 6
    accum: int = 4
    loss: str = 'pairwise'  # pairwise / mse / rmse / mae / huber
    pairs: int = 16384
    return_scale: float = 100.0  # 回归类loss使用百分数收益
    huber_delta: float = 1.0
    amp: bool = True
    workers: int = 0  # Windows mmap 默认不启用多进程
    seed: int = 42
    device: str = 'auto'
    output: Path = Path(__file__).resolve().parent / 'outputs'


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
