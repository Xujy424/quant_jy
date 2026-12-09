# DeepAlpha：扁平化金融面板训练框架

## 1. 文件结构与职责

```text
DeepAlpha_flat/
├── data/prepare.py         # 原始数据 → NPY面板缓存
├── dataset/
│   ├── dataset.py          # mmap、样本与日期切分（合并原DataPool）
│   └── dataloader.py       # 一个Loader：逐日/日期块缓存、预取、设备传输
├── models/
│   ├── backbone.py         # Transformer、行业内注意力
│   ├── hybrid.py           # Base / Concat / FiLM / MoE / MoE-Static
│   ├── gru.py              # 全因子残差GRU，可选状态
│   └── __init__.py         # 模型的取数窗口声明与创建
├── config.py               # 训练实验参数
├── losses.py               # Huber / MSE / RMSE / MAE / Pairwise
├── trainer.py              # 训练、验证Loss选模、预测、保存
├── main.py                 # 固定 Train / Valid / Test
├── main_rolling.py         # 滚动、最佳权重接续、拼接OOS
├── backtest.py              # 最终Alpha × 原始1日VWAP收益，独立回测
└── smoke_test.py           # 小型合成数据回归测试
```

不再依赖 DataPool、多个 Dataset/Loader 子类、注册器或额外配置框架。模型统一接收 `model(x)`，标签 `y` 不传入模型。DataLoader 只负责取数与传输。

## 2. 使用方法

建议将新工程作为独立目录保留，不与旧 DeepAlpha_v3 的文件混合。环境需要 Python 3.10+、NumPy、pandas、PyTorch（建议 2.4+，CUDA 版本按服务器环境安装）；回测绘图另外需要 matplotlib。

1. 编辑 `data/prepare.py` 顶部路径，特别是 `MONITOR_ZIP`、`MONITOR_DATES`。原始 signal/industry/VWAP 的日期和股票轴沿用旧工程的约定，monitor 单独精确匹配日期。`OUTPUT` 默认 `ROOT/prepared_flat`，运行一次即可。目标目录不得已存在，防止误覆盖原数据或被中断的缓存。
2. 编辑 `config.py`，使 `data_dir` 与上面的 `OUTPUT` 一致；`models` 可设为 `('base',)` 或其他组合，默认顺序运行六个模型。`device='cuda'` 使用当前可见GPU，`auto` 自动选择。显卡选择可用启动环境变量 `CUDA_VISIBLE_DEVICES`，并行任务请分别设置不同的 `output` 路径，避免结果文件互相覆盖。
3. PyCharm/VS Code 直接 Run `main.py` 或 `main_rolling.py`。两者共用一套配置和训练器，无需命令行参数。已存在同名模型结果目录时需要改输出目录，防止混用旧结果。
4. 可独立运行 `smoke_test.py` 验证本地环境与代码接口。

## 3. 数据协议

所有模型矩阵都使用连续的 NPY + `np.load(..., mmap_mode='r')`，因子按照日期、股票、特征排列，不展开重复历史窗口。原始股票轴 `ticks` 与有效股票位置 `stock_ids` 分开保存，预测时恢复至原始股票轴。

| 文件 | 形状 | 说明 |
|---|---|---|
| dates.npy | [T] | 日期 |
| ticks.npy | [N_raw] | 原始股票轴 |
| stock_ids.npy | [N] | 有效股票在原始轴的位置 |
| pv.npy / fund.npy | [T,N,F] | 各域因子，含最后一列覆盖率 |
| pv_valid.npy / fund_valid.npy | [T,N] | 各域有效性 |
| active.npy | [T,N] | 两域有效性并集，不看未来标签 |
| state.npy | [T,M] | T-1 市场状态 |
| industry.npy | [T,N] | 行业编码，-1未知 |
| label_1d.npy / label_5d.npy | [T,N] | 标准化训练标签 |
| metadata.json | — | 特征文件、类型、名称、标签和预处理信息 |

- Signal：逐日逐因子截面 Z-score、±5 截尾、缺失填0、保留覆盖率；仍排除原分域之外的因子（如 sjk003）。
- VWAP：原文件已经是远期收益率，直接取 `ret[t+1]`，不重复计算收益；各期限独立每日截面 Z-score，不截尾，NaN 保留，常数截面设0。标准化使用六位股票轴内所有有限收益，与前一版口径一致；训练样本由当日 `active` 决定。1/5日末端分别保留2/6个无完整标签日期。
- Monitor：沿用25项原始候选+4项指数趋势、过去252交易日（不含当日）标准化，最少60观测、±5 截尾、剩余缺失填0。覆盖率与连续缺失筛选截止日默认提前至2019-12-31，早于首次滚动验证期，避免用后期数据决定模型输入维度；实际保留维数以metadata为准。所有滚动窗口共用同一状态列集合。仅保存T-1版本。若提前首次测试日期，必须相应提前筛选截止并重新准备。上游monitor自身的PIT口径仍需数据提供方确认。
- Industry：只存一份已对齐编码。

由于标签已标准化，`return_scale=1.0`，Huber delta=1.0。模型评价IC/RankIC在相同有效截面下对正线性标准化不变；经济收益、净值、夏普必须由原始收益计算。旧缓存不可直接作为新版输入；旧模型早停为RankIC，本版两个入口均按最小valid loss早停，结果不能视为纯架构变更的控制变量实验。

## 4. 两个训练入口

### 固定划分

默认 Train: 数据起点至2022-12-31；Valid: 2023；Test: 2024。60日历史窗口、5日收益，T+1成交。训练/验证样本均剔除收益退出日超过各自截止日的样本。

### 滚动划分

默认首次Test为2021-01-01及其后的第一个可用交易日，固定1008个交易日Train、63个交易日Valid、63个交易日Test；每次推进63个交易日，末段可以不足63日。窗口长度指日期区间，实际可训练的样本数还须扣除边界处未成熟标签及数据最初的Lookback。模型历史窗口可引用训练区间之前已知的特征。

每个模型独立执行：

```text
窗口1：随机初始化 → Train → 最小Valid Loss的checkpoint W1 → Test1
窗口2：加载W1权重 → Train → 最小Valid Loss的checkpoint W2 → Test2
窗口3：加载W2权重 → Train → 最小Valid Loss的checkpoint W3 → Test3
...
拼接 Test1、Test2、Test3 ... → 统一 OOS Alpha / IC / RankIC
```

网络仅初始化一次。每个窗口训练至少一个epoch；以当期训练过的epoch中最低valid loss为准（不把续训前的epoch 0列入候选），每次结束都恢复最佳权重；AdamW和AMP scaler在新窗口重建，不传递旧动量。前一窗口测试预测不参与选模，但其已经成熟的真实标签可在随后窗口正常用于训练/验证。继承权重意味着模型可能保留更早历史的信息，这是warm-start而非独立从零滚动估计。若valid_days大于test_days，相邻验证区间会重叠；默认相等。

**边界规则：** 若信号位置为t、预测期限h，则退出位置是t+1+h；训练退出必须早于Valid第一天，验证退出必须早于Test第一天。Test信号不重叠；所有测试日期均输出预测，包括最后没有完整标签的日期（不参与IC）。评价可以事后使用已成熟的测试标签，但它们不参与当期训练/选模。测试结果整体拼接后再计算ICIR，不对窗口ICIR求均值。

## 5. 取数与速度

`models.input_spec()` 声明 `{特征域:历史天数}`、哪些域构造联合padding以及是否需要行业图；新增模型不必改Dataset/Loader/Trainer，只需增加模型及取数声明。Dataset支持 `[T,N,F]` 个股特征和 `[T,F]` 市场特征的统一协议；其它原始数据集由其prepare转换至同一协议。当前是日频完整截面样本，不承诺适用于任意非面板数据。

- Transformer+GAT：pv读60日，fund读当日，状态版只读当日对应T-1向量。
- GRU：pv/fund均读60日，状态版读对应的60个T-1状态向量；无状态模型不映射状态文件。
- CUDA Loader：以32个日期为块，对每个域只取 `B+L-1` 个连续截面，直接拷入pinned buffer、单线程有界预取、一次块传GPU，再在GPU构造每日Tensor。CPU或关闭`gpu_cache`时走逐日读取路径。可调低 `block_size` 控制显存/主机锁页内存；未硬编码某张显卡。
- AMP、梯度累积、AdamW、梯度裁剪保持支持；验证Pairwise每天固定随机股票对，使epoch之间的验证loss可比较。

合成测试通过不代表真实服务器加速已经实测；真实GPU吞吐、显存峰值、上游数据口径仍需在服务器确认。

## 6. 输出

`outputs/fixed/<model>/`：config.json、train_log.csv、best_model.pt、alpha.npy、alpha_dates.npy、alpha_ticks.npy、daily_metrics.csv、metrics.csv；MoE另有gate_weights.npy。

`outputs/rolling/<model>/`：上述最终预测及指标（最优模型分别保存在每个窗口），另外有windows.csv和 `windows/001/`、`windows/002/` … 中的每次训练日志和最佳模型权重。windows.csv记录实际信号起止、最后标签退出日期、测试起止、最佳epoch/valid loss及warm-start来源。整体结果直接作为回测输入。各入口还生成comparison.csv。

运行 `backtest.py` 前将顶部 `MODE` 设为 `fixed` 或 `rolling`，直接点击 Run。默认自动读取对应输出目录下所有已完成预测的模型，`START, END` 可选限定信号日期。只读取最终 `alpha.npy`、`alpha_dates.npy`、`alpha_ticks.npy` 与原始 `vwap_ret.bin` 及其日期和股票轴。信号日 T 对应原始收益第 T+1 行，即 VWAP[T+2]/VWAP[T+1]-1，不使用训练标签，不对收益再标准化。每日共同有效股票按原始模型分数分10组（组内等权），多空各50%敞口；每日调仓，换手按漂移后权重计算。输出IC/RankIC、ICIR/RankICIR、各组净值、多头和多空对比、年化/波动/夏普/回撤/Calmar/换手。默认不扣费，不加原始因子等权基准；缺失收益暂按零估值并记录敞口，初始建仓不计入平均换手，无真实交易约束。
