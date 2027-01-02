# Models：股票预测与市场状态建模

本目录负责离线数据准备、模型训练、样本外预测和研究分析。实验参数在 Python 文件中显式填写，不需要命令行参数。

训练入口是 `main.py`：**一个进程启动多个模型，共享 CPU 数据集和数据块，每张 GPU 运行一个模型**。模型各自维护优化器、最佳权重和早停状态，按训练、验证、预测阶段同步。

## 目录

| 文件或目录 | 功能 |
| --- | --- |
| `main.py` | 实验配置、多卡任务分配、时间切分和训练调度 |
| `config.py` | `Config`、固定切分和滚动切分参数定义 |
| `dataset.py` | mmap 数据读取、训练期因子筛选、时间边界检查 |
| `dataloader.py` | 日期块读取、共享 CPU 缓冲、设备侧取数 |
| `trainer.py` | 损失计算、训练、早停、预测与结果保存 |
| `losses.py` | CCC、IC、排序和点预测损失 |
| `models/` | 模型实现；`__init__.py` 声明各模型输入需求 |
| `data/prepare_style_rotation.py` | 生成特征、标签、掩码、行业分组和市场状态 |
| `data/prepare_labels.py` | 在已有 prepared 数据上生成其他标签变换版本 |
| `expanse/cumulative_ret_ic.py` | 月均 IC / RankIC 和累计收益图 |
| `expanse/style_rotation.py` | 风格收益、回归暴露和滞后截面相关性分析 |
| `expanse/mean_predictions.py` | 对配置的已有预测文件取均值 |

## 运行顺序

从项目根目录执行，先编辑各脚本内的路径与参数：

```bash
python CalcAlpha/Models/data/prepare_style_rotation.py
# 需要其他标签版本时再运行：
python CalcAlpha/Models/data/prepare_labels.py
python CalcAlpha/Models/main.py
```

当前依赖项目内的 `CalcAlpha.baseline`、`GetData`、`SingleFactorTest`，以及 NumPy、pandas、PyTorch、SciPy、Matplotlib 等模块。模型训练不需要重新准备每个模型独立的数据副本。

## 数据准备

编辑 `data/prepare_style_rotation.py` 顶部的 `LOCAL_ROOT`、`ROOT`、`OUTPUT` 和 `LABEL_HORIZON`。prepared 目录由 `OUTPUT` 指定，训练时将 `data_dir` 指向该目录。

输出目录必须不存在，脚本不会覆盖已有目录。完整运行结束才写入 `metadata.json`；中途失败的目录不能作为完整训练数据使用。

### 数据 shape 与索引

记 `T` 为有效 signal 日期数，`N` 为紧凑股票轴长度，`F_pv` / `F_fund` 为两类输入因子数（不含覆盖率），`S` 为通过覆盖率筛选的状态数。具体 shape 如下：

| 文件 | shape / dtype | 说明 |
| --- | --- | --- |
| `dates.npy` | `[T] / datetime64[D]` | 严格递增交易日 |
| `ticks.npy` | `[N] / string` | 股票代码，定义紧凑股票轴顺序 |
| `stock_ids.npy` | `[N] / int64` | 紧凑轴编号 `0..N-1` |
| `pv.npy` | `[T,N,F_pv+1] / float32` | 最后一列是每只股票当日量价有效因子比例 |
| `fund.npy` | `[T,N,F_fund+1] / float32` | 最后一列是每只股票当日基本面有效因子比例 |
| `pv_factor_coverage.npy` | `[T,F_pv] / float32` | 每个量价因子在当日 active 股票中的覆盖率 |
| `fund_factor_coverage.npy` | `[T,F_fund] / float32` | 每个基本面因子的当日覆盖率 |
| `industry.npy` | `[T,N] / int32` | 行业编码，缺失为 -1，0 是有效编码 |
| `state.npy` | `[T,S] / float32` | 每日全市场状态向量，无股票轴 |
| `label_1d.npy` / `label_5d.npy` | `[T,N] / float32` | 截面处理后的收益，无效元素为 NaN |
| `active.npy`、`*_valid.npy` | `[T,N] / bool` | 预测股票池及各输入域有效掩码 |

例如 `pv[t,n,k]` 对应 `dates[t]`、`ticks[n]` 和 `metadata.features.pv.names[k]`。`state[t,s]` 对应 `dates[t]` 与状态列名，不复制到每只股票。原始本地股票数据先按自己的 axis 计算风格收益等状态量，之后才将 `[日期,S]` 按日期对齐 signal。

每个滚动训练窗口还会根据训练期覆盖率筛选 `pv` / `fund` 因子列，附加 coverage 列始终保留，因此实际输入宽度可能随窗口变化。prepared 文件中的缺失特征虽填 0，仍要结合 valid mask 理解；0 不保证代表原始观测有效。`active` 不要求未来标签有效，训练时再按有限标签筛样本。

### 行业分组文件

行业分组采用变长拼接格式，而不是 `[T,N]` 矩阵：

| 文件 | shape | 说明 |
| --- | --- | --- |
| `industry_fund_groups_indices.npy` | `[M] / int64` | 所有日期、所有行业组的节点编号拼接 |
| `industry_fund_groups_group_ptr.npy` | `[G+1] / int64` | 每个行业组在 indices 中的边界 |
| `industry_fund_groups_day_ptr.npy` | `[T+1] / int64` | 每天所含行业组在 group_ptr 中的边界 |

节点编号相对当天 `active[t]` 为真的股票列表。要恢复紧凑全局股票编号，可用 `active_global = np.flatnonzero(active[t])`，再取 `active_global[indices[group_ptr[g]:group_ptr[g+1]]]`。`M` 是节点总数，`G` 是所有日期行业组数。

### metadata.json 示例

metadata 不重复存储 shape 和 dtype（由 NPY 文件头定义），而是说明文件路径、列顺序、数据作用域和准备流程。以下是结构示例，列名和路径仅作说明；实际 state 名单还包含筛选后保留的其他市场指标。

```json
{
  "features": {
    "pv": {
      "file": "pv.npy",
      "scope": "stock",
      "names": ["example_factor", "coverage"],
      "factor_coverage": "pv_factor_coverage.npy",
      "processing": {
        "zscore": true,
        "winsor": [0.01, 0.99],
        "min_N_coverage": 0.1,
        "min_count": 2,
        "fillna": 0,
        "label_horizon": 1
      }
    },
    "industry": {
      "file": "industry.npy",
      "scope": "stock",
      "source": "/data/local/stock/industry/industry.bin",
      "processing": {"missing": -1, "alignment": "signal_date_and_tick"}
    },
    "industry_fund_groups": {
      "file": "industry_fund_groups",
      "scope": "cross_section",
      "layout": "groups",
      "processing": {"category": "industry", "valid": "fund", "index": "active_relative"}
    },
    "state": {
      "file": "state.npy",
      "scope": "market",
      "names": ["risk/realized_volatility", "style_return/beta"],
      "fit_end": "2019-12-31",
      "source": "/data/local/median_variables/monitor",
      "style_return_sources": {"beta": "/data/local/stock/barra/beta.bin"},
      "processing": {
        "lag": 0,
        "window": 252,
        "min_periods": 60,
        "clip": 5.0,
        "coverage": 0.95,
        "max_gap": 20,
        "style_returns": {
          "method": "FactorBase.cal_barra_ret",
          "return_field": "d_essentials/pct",
          "exposure_lag": 1,
          "return_lag": 0
        }
      }
    }
  },
  "labels": {
    "1": {
      "file": "label_1d.npy",
      "execution_lag": 1,
      "normalization": "cross_section_zscore",
      "winsor": [0.01, 0.99],
      "source": "/data/input/vwap_ret.bin",
      "universe": "tradable_t_and_finite_y_and_any_finite_raw_x",
      "invalid_return": "nonfinite"
    }
  },
  "masks": {
    "pv": {"file": "pv_valid.npy", "scope": "stock"},
    "fund": {"file": "fund_valid.npy", "scope": "stock"},
    "active": {"file": "active.npy", "scope": "stock"},
    "pv_fund": {"file": "pv_fund_valid.npy", "scope": "stock"}
  }
}
```

`scope=stock` 表示带股票轴的密集数据；`scope=market` 表示 `[T,S]` 市场向量；`scope=cross_section` 且 `layout=groups` 表示变长分组。`names` 与密集数组最后一维逐列对应。`fit_end` 记录准备期筛选数据截止时间，Dataset 会检查它没有晚于训练边界。`source` 字段只记录来源，不要求训练时重新读取原始文件。

市场状态包括资金流、风险、风格监控指标、指数趋势和 **10 个风格因子日收益**：

`beta`、`btop`、`size`、`nonlinear_size`、`momentom`、`residual_vol`、`liquidity`、`leverage`、`growth1`、`earnings_yield`。名称沿用数据库字段。

风格收益通过 `FactorBase.cal_barra_ret()` 计算：前日股票风格暴露解释当日收盘收益，同时控制行业。原始数据使用本地 `axis`，由 `DataPool` 识别文件形状和 dtype；回归后得到 `[日期,10]`，再按日期对齐 signal，拼入市场状态。

市场状态使用历史滚动统计量标准化，并根据 `STATE_TRAIN_END` 之前的数据筛选覆盖率。新增十列若未通过筛选会报错，不会静默丢弃。它们使用当日收盘信息，适用于收盘后产生、下一交易日执行的信号。

修改状态特征后需重新准备数据；`LABEL_HORIZON` 必须与训练的 `Config.horizon` 一致。

## 配置与多卡训练

实际实验参数以 `main.py` 的 `make_config()` 为准，`config.py` 提供类型和默认值。文件底部 `tasks` 显式决定运行哪些模型及分配的设备，例如：

```python
run(
    cfg=make_config(),
    tasks=[
        {'model': 'film', 'device': 'cuda:0'},
        {'model': 'moe', 'device': 'cuda:1'},
        {'model': 'base', 'device': 'cuda:2'},
    ],
)
```

GPU 编号是**当前进程可见编号**，从 0 开始；设置 `CUDA_VISIBLE_DEVICES` 后会重新映射。当前入口运行 `cuda:0` 上的 CostTrace，普通多模型实验可使用上面的 `tasks` 写法。不同并行模型应分配不同 GPU。

| 参数 | 说明 |
| --- | --- |
| `data_dir`、`output` | prepared 输入目录和实验输出目录 |
| `horizon`、`label_variant` | 标签持有期及变换版本 |
| `lookback` | 时序模型历史长度，单位为交易日 |
| `split` | `FixedSplit` 或 `RollingSplit` |
| `hidden`、`heads`、`layers`、`gat_layers` | 网络结构 |
| `loss`、`loss_params` | 损失名称或按模型配置的字典 |
| `epochs`、`patience` | 最大训练轮数及验证早停耐心值 |
| `lr`、`weight_decay`、`optimizer` | 优化器设置 |
| `accum` | 梯度累计的有效交易日数 |
| `scheduler` | `None` 或 `plateau` |
| `cpu_threads` | 共享进程的 CPU 算子线程数 |
| `block_size`、`gpu_cache`、`prefetch` | CPU 日期块大小、GPU 多日缓存及 CPU 异步预取 |
| `costtrace_chunk_size` | CostTrace 网络每块股票×历史日期的目标数量，默认 512 |
| `costtrace_cache_events` | 在梯度累积块和固定权重推理中复用历史事件编码，默认开启 |
| `save` | 是否额外将样本外预测写入 `factor_pool`；本地预测始终保存 |

滚动切分示例：

```python
split=RollingSplit(
    first_test='2021-01-01', test_end='2024-12-31',
    train_days=252 * 3, valid_days=252 // 2, test_days=252,
)
```

天数均为交易日。切分会处理标签跨界和状态特征筛选截止日期，因此实际首个测试日可能晚于请求日期。因子覆盖率筛选仅使用各窗口训练期。滚动窗口间会继承可匹配权重，输入列发生变化时按原始列索引映射。

## Dataloader：CPU 预取与多模型共享块

单模型 loader 将数据读取分成 CPU 准备和设备消费两段。CPU 根据日期准备一块密集特征、掩码、行业分组节点和 active 股票索引；GPU 模式下会复制到锁页内存。`prefetch=True` 使用单个 CPU 线程提前准备下一块，使 CPU 整理下一块时 GPU 可以计算当前块。关闭预取时，两段顺序执行。

多模型入口改用 `SharedBlocks`：一个 CPU 生产线程对每个日期块只执行一次准备，再将同一个 host block 的引用放入各模型独立的队列。每个模型由自己的 worker 把该块需要的字段传到对应 GPU，并在设备上逐日切片。这样不会为每个模型重复读取和整理相同日期块；模型参数、优化器、GPU 张量和消费速度仍彼此独立。

每个模型队列容量为 1，因此 CPU 最多为每个模型留一块待消费数据。生产线程分发完当前块后会准备下一块；若某个模型队列已满，生产线程会等该模型消费后再继续。模型可以短暂领先，队列会缓冲速度差；领先到队列上限后会等待慢模型。所有活跃模型完成一个训练阶段后，主流程再统一进入验证；所以模型可以在阶段内快慢不同，但 epoch 边界仍同步。`CPU_blocks_read` 表示该阶段 CPU 准备的块数，每个共享块只计一次。

`block_size` 控制一次准备多少个训练日期。`prefetch` 控制 CPU 是否异步准备下一块；`gpu_cache` 控制 GPU loader 是否按多日块传输并在设备内切片，关闭时以单日块传输。三者控制不同环节。共享 host block 在队列和 worker 持有的引用都释放后才回收；队列有界，避免速度差扩大时无限积累内存。

### localdata 与 CostTrace

`python -m CalcAlpha.Models.data.costtrace` 只生成字段 metadata。`PanelDataset` 打开 localdata 的只读 memmap，`PanelLoader` 按日复制到连续 CPU 内存再搬到设备，`CostTraceVLevel` 内部调用 `FeatureStream` 计算特征。

| 字段 | 原始形状 | 单日 batch | FeatureStream 内部 |
| --- | --- | --- | --- |
| 日频 | `[D,N]` | `[N]` | `[N]` |
| 分钟频 | `[D,241,N]` | `[241,N]` | `[N,241]` |

原始视图按有效股票轴截取，CPU 只做一次 staging 复制。递推状态保留全部股票，神经网络输入、标签标准化和预测输出使用当天 `tradable_t == 1` 的股票。预热日期只更新状态，不计算损失；日志分别统计预热和目标日期。

训练时，同一次参数更新前的权重固定，历史事件编码可以复用。每日反向先累计到编码叶子，更新前重算编码器并回传累计梯度，再统一 unscale、裁剪和更新参数。缓存随参数更新清空；连续累积 16 天通常覆盖 55 个事件日期。缓存会额外占用设备内存，可以关闭 `costtrace_cache_events` 恢复逐日编码。

验证和预测时，编码缓存只保留当前 40 日，不保留梯度；加载权重、切换训练模式或重放数据时清空缓存。分块和 checkpoint 继续限制中间激活占用，`costtrace_chunk_size` 与读数参数 `block_size` 分别控制两个环节。

## 模型

| 名称 | 输入及市场状态使用方式 |
| --- | --- |
| `base` | 量价时序 + 当日基本面行业分组，不使用市场状态 |
| `concat` | 基础模型加入当日市场状态拼接 |
| `film` | 使用市场状态进行 FiLM 条件调制 |
| `moe` | 使用市场状态的混合专家模型 |
| `moe_static` | 静态混合专家，不读取市场状态 |
| `gru_base` | 量价和基本面历史序列 |
| `gru_state` | GRU 输入额外包含市场状态历史序列 |
| `cross_transformer` | 量价及基本面历史序列和各域掩码 |
| `mlp` | 当日量价和基本面特征 |

具体输入以 `models/__init__.py` 的 `input_spec()` 为准，模型构建由 `build_model()` 统一负责。普通损失支持 `ccc`、`ic`、`pairwise`、`mse`、`mae`、`rmse`、`huber`，另可使用模型自定义损失。`lgb_params` 为预留配置，当前共享训练流程使用 PyTorch 模型。

## 训练输出

模型输出包括配置 `config.json`、拼接样本外预测 `alpha.npy`、对应的 `alpha_dates.npy` / `alpha_ticks.npy`，以及训练摘要 `metrics.csv`。窗口训练还会保存最佳权重及相关记录，具体路径由主入口组织。

`metrics.csv` 是训练摘要，不是策略回测绩效。IC 和收益分析单独运行 `expanse` 脚本。日志分别显示历史预热和目标日期，在首日、每 250 日、阶段结束或距上次打印超过 30 秒时更新。

## 研究图表

### 累计收益与 IC

编辑 `expanse/cumulative_ret_ic.py` 底部 `run(...)` 的模型字段、日期和输出目录后运行：

```bash
python CalcAlpha/Models/expanse/cumulative_ret_ic.py
```

只保存两张图：

- `ic.png`：上方月均 Pearson IC、下方月均 RankIC；月份为横轴、模型为纵轴，共用零中心色阶。
- `cumulative_ret.png`：多头累计超额和多空累计收益。每天最高、最低组各 100% 仓位，组内按预测绝对值加权，多空总敞口 200%。

收益使用 `vwap_ret.shift(-1)`。市场基准为流通市值加权；超额先逐日相减再复利。`model_mean` 是原始预测先平均再构建组合，不是收益曲线的平均。分析不含费用、冲击成本或融券限制。

### 风格轮动

编辑 `expanse/style_rotation.py` 底部 `run(...)` 的以下参数，其余路径等参数保持完整：

```python
names = {'film': 'film_prediction',
         'moe': 'moe_prediction'}
window = 62
```

示例中的预测字段名需替换为实际 `factor_pool` 字段。`window` 同时控制回归长度和展示间隔。设为 62 即用过去 62 个交易日回归，每 62 个交易日展示一次，不足完整窗口的尾部不展示。

- `style_returns.png`：公共风格收益，只画一次；窗口内日风格收益加总。
- `序号_模型名_exposure.png`：每模型一张，上方 exposure 热力图，下方同期、滞后一期、滞后两期相关性曲线，以不同颜色区分。

exposure 是多空组合日收益对同期风格日收益的含截距多元 OLS 系数。收益和暴露分别设色阶，各模型暴露共用色阶，不做截面标准化。曲线在风格截面上计算 `exposure_t` 与 `return_t`、`return_(t-1)`、`return_(t-2)` 的 Pearson 相关。一期等于 `window` 个交易日；先在完整窗口轴上平移，再隐藏全空列。

上述回归暴露为事后估计，相关性描述同期或历史风格收益与暴露的匹配，不能直接当作未来风格收益预测能力。

## 常见问题

- **GPU 不存在**：检查 `torch.cuda.device_count()` 和底部 `tasks`，不要将物理卡编号直接当作进程可见编号。
- **验证集索引报浮点错误**：天数使用整数表达式，如 `252 // 2`。`RollingSplit` 会将 `126.0` 转为整数，拒绝非整数天数。
- **Barra 文件大小不匹配**：本地数据按 `axis` 读取，不能用 signal 轴推断原始形状，也不能假定所有字段都是 float32。
- **prepared 目录已存在**：换用新输出目录或自行处理旧目录，不要将中途失败的目录直接用于训练。
- **市场状态筛选期越界**：检查 `STATE_TRAIN_END` 与训练、验证边界；数据集会拒绝使用验证期之后筛选出来的特征。
- **计算慢**：风格收益包含逐日股票截面回归；更多模型也会增加各自的预处理及绘图成本。训练时共享的是 CPU 数据读取，模型计算和 GPU 显存不共享。
