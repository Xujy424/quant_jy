# DeepAlpha v3：离线准备 + 只读训练

参考原 v3 的 DataPool / Dataset / Models / Loss / Trainer 职责划分，保留 DeepAlpha 的并行 Transformer + 行业 GAT、Baseline / Concat / FiLM / MoE 四种融合模型及静态 MoE 对照。不引入多阶段训练、网格搜索、分布式训练等额外模块。

## 1. 数据目录

默认 `config.py` 的 `DataConfig.root` 为服务器当前路径：

```text
/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk/
  factor_trade_dates.npy
  factor_name.npy
  stock_tick.npy
  signal.bin              # little-endian float32 [T,F,N]
  vwap_ret.bin            # little-endian float64 [T,N]
  industry_aligned.bin    # little-endian int32 [T,N], -1 未知，0 为有效行业
  market_state/
    market_state.bin      # float32 [T,M]，已滚动标准化
    market_state_lag1.bin
    market_state_dates.npy
    market_state_names.npy
    metadata.json
  prepared/               # 运行 prepare_data.py 后生成
```

无需复制数据到代码目录。修改 `DataConfig.root` 或在准备和训练命令中同时使用 `--root /path/to/data`。可选 `--prepared-dir` 更换缓存子目录（也支持绝对路径）。流通市值不参与当前模型训练，未加入取数链路。

## 2. 独立离线准备（每种预处理口径只执行一次）

```bash
python -u ./Models/DeepAlpha_v3/prepare_data.py
```

默认认为 signal 已处理好：保留所有有限原始值，不进行二次标准化或截尾；NaN/Inf 填零，先记录价量/基本面分域覆盖率与有效性，再计算当日股票池和历史时间步遮罩。剔除非六位股票位置及未知因子域（sjk003）。输入不使用未来标签筛选。对齐后的行业编码原样保存，负值统一为 -1。

如需复现旧版的每日截面 z-score + ±5 截尾口径，在独立缓存目录中执行：

```bash
python -u ./Models/DeepAlpha_v3/prepare_data.py --zscore --clip 5 --prepared-dir prepared_zscore
```

Z-score 只使用同一历史日的有效股票，常数和全空列安全处理。可单独设置 `--clip 5`（不标准化）；默认两项均关闭。真实 signal 未上传，因此无法核实其原始标准化、异常值尺度或 PIT 可得性。若原值尺度过大，建议检查并选择标准化缓存；必要时测试 `--no-amp`。

标签：若原始 ret[t] = VWAP[t+1]/VWAP[t]-1，则缓存 label[t] = ret[t+1] = VWAP[t+2]/VWAP[t+1]-1，最后两日 NaN。标签不参与股票筛选。原始 VWAP 定义需由数据生产方确认。

市场状态直接读取此前生成的 29 维文件，不重复标准化；校验日期轴、维度及筛选截止日期。若需从 monitor.zip 重做，可在同一入口显式调用：

```bash
python -u ./Models/DeepAlpha_v3/prepare_data.py \
  --monitor-zip /path/monitor.zip --monitor-dates /path/dates.npy \
  --prepared-dir prepared_new
```

此操作会重写 `root/market_state`（可加 `--state-dir market_state_new` 指定新目录）。状态先在 2010 年开始的原始时间轴上做过去 252 日、最少 60 日、不含当日的滚动标准化，截尾 ±5，再精确对齐因子日期。训练期内覆盖率≥95%、连续缺失≤20 日的指标保留（T、T-1 口径均满足），少量缺失填零。默认使用 T-1；是否真正满足 PIT 取决于原始指标的计算和发布时间。具体指标见 `preprocessing/市场状态处理说明.md`。

如果仅准备 Baseline 或静态 MoE，可用 `--without-state`；但以后训练状态模型需要包含状态的缓存，建议直接默认准备完整数据。

缓存文件 `pv.bin`、`fund.bin` 使用 `[T,有效股票,N_features]` 连续布局，float32。标签、行业、股票池及各域有效性保存为 `.npy`。不会预展开所有历史窗口。`metadata.json` 保存数据口径、源文件大小及修改时间、特征维度和状态信息。原始数据更新后请明确重做缓存（`--overwrite` 或新目录），训练不会自动刷新。缓存约 36.8 GB（按 2187 日、5467 股票、764 因子及覆盖率计算），准备时需要相应额外空间；覆盖缓存时需有空间同时保存旧、新两套。请勿在训练使用缓存时覆盖它。缓存不需要上传到代码仓库。

## 3. 测试与训练

```bash
python ./Models/DeepAlpha_v3/smoke_test.py
python ./Models/DeepAlpha_v3/smoke_test.py --device cuda
```

合成数据测试独立于真实文件。然后真实数据短模型测试：

```bash
python -u ./Models/DeepAlpha_v3/main.py --model base --device cuda --epochs 1 --hidden 64 --lookback 10 --output ./outputs/v3_debug
```

对照旧模型（使用刚才生成的 z-score 缓存）：

```bash
python -u ./Models/DeepAlpha_v3/main.py --prepared-dir prepared_zscore --model base --device cuda --epochs 1 --hidden 64 --lookback 10 --shuffle-block 1 --output ./outputs/v3_zscore_debug
```

保持模型规模、样本区间、Loss 不变进行比较；即使标准化口径相同，新 loader 的随机数生成与旧实现不同，不承诺逐位相同的模型权重。`--shuffle-block 1` 恢复全局随机日期，而默认 32 日块内和块间随机，改善磁盘局部性。

正式训练（默认 Pairwise，最大 10 轮，连续 6 轮验证 RankIC 未改善早停）：

```bash
python -u ./Models/DeepAlpha_v3/main.py --model all --device cuda --epochs 10 --hidden 64 --lookback 10 --output ./outputs/v3_ablation
```

还可用 `--model moe_static`、`--loss huber`（也支持 mse/rmse/mae）、`--state-lag 0`（需确认当日状态已可得）、`--patience 4`、`--no-prefetch`、`--no-amp`。使用非默认缓存时训练命令必须同样指定 `--prepared-dir`。默认固定 Train 2016–2020 / Valid 2021 / Test 2022–2024；训练与验证的最后标签价格日期不越界，测试末尾无标签的日期仍输出 Alpha。

## 4. 工程职责

- `config.py`：数据根目录、切分、模型、训练配置。
- `prepare_data.py`：唯一离线准备入口；所有原始数据清洗、可选标准化、标签构造和缓存写出。
- `preprocessing/prepare_state.py`：市场状态原始数据处理；准备阶段可调用。
- `dataset/datapool.py`：只读缓存、字节数/形状校验、时间切分。
- `dataset/dataloader.py`：按信号日读取完整股票截面、组装历史窗口、CPU 行业分组、有界单线程预取，CUDA pinned memory。
- `models/`：公共 Backbone 与各独立模型脚本、模型注册。
- `losses.py`：排序及回归损失，不以 IC 为训练损失。
- `trainer/supervised.py`：AdamW、AMP、梯度累积、训练进度、早停、最优模型恢复及预测。
- `trainer/metrics.py`：IC、RankIC。
- `main.py`：统一调度，训练不会隐式读取或重算原始数据。

每轮连续更新模型参数；验证 RankIC 创新高独立保存 `best_model.pt`，训练结束恢复最佳权重再测试。输出 `train_log.csv`、`metrics.csv`（含 best_epoch）、`daily_metrics.csv`、`alpha.npy`、`alpha_dates.npy`、`alpha_ticks.npy`，以及 MoE gate 权重。Alpha 恢复原始股票轴（含填充位置 NaN）。各次实验用不同 `--output` 避免覆盖。

## 5. 性能与验证范围

一次性准备消除每个滚动窗口重复标准化和分域转置；训练仍需读取窗口并传输 GPU，无法消除全部 I/O。采用局部随机、预取及 CUDA pinned memory；CPU 计算行业索引而非 GPU 每层 unique/nonzero，同行业分块点积注意力不创建全市场邻接矩阵。实际 GPU 和存储吞吐决定速度，网络盘可能成为瓶颈；尚未在真实 42 GB signal 或 CUDA 上做性能实测。`test_log.txt` 为实际 CPU 合成数据端到端验证日志，真实市场状态重建值与旧版逐元素相同。不要将合成数据 RankIC 当作投资效果。
