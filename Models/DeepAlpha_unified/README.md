# DeepAlpha 最终版

Python 3.10+，`pip install -r requirements.txt`。先运行 `python smoke_test.py` 验证合成数据链路。市场状态已对齐，默认29维，不再拼接缺失标志。

## 数据准备
在 config.py 修改 root（默认 `D:\3. projects\sjk\factor_data`）。目录须含：

- factor_trade_dates.npy、stock_tick.npy、factor_name.npy：原始三个轴。
- signal.bin：float32，[T,F,N]，按日动态 memmap 读取。
- vwap_ret.bin：float64，[T,N]。假设原始行t表示 VWAP[t+1]/VWAP[t]-1，固定读取t+1行作标签，即 VWAP[t+2]/VWAP[t+1]-1。须核实源标签生成口径；不使用5日标签。
- industry.npy：历史行业编码 [T,N]，必须与原始因子日期和股票轴一致；未知填 -1 或 NaN。尚未提供，需自行补齐；禁止用当前行业回填历史。
- 可选 universe.npy：bool [T,N]，仅使用信号日已知信息。

将随项目提供的 market_state/ 文件夹复制到 root（不是代码目录）；该文件夹已包含对齐的T日与T-1日 float32 [2187,29]，默认T-1。详见数据目录下 market_state/市场状态处理说明.md。原始监控股票轴 stock_ticks.npy 与因子股票轴长度不同，不直接用于GAT行业映射。

所有相对数据路径均相对于 root。`--root` 会同时切换因子与市场状态路径；若市场状态文件直接平铺在 root，使用 `--state-dir .`。训练输出仍放在代码目录 outputs/。

## 运行
```bash
python smoke_test.py
python main.py --model base --epochs 1
python main.py --model all --epochs 1
python main.py --model all --loss huber
```
默认 Pairwise Logistic（每日16384对），支持 mse/rmse/mae/huber；回归类目标为百分数收益。IC仅用于评价，验证RankIC早停。显存不足先用 `--hidden 64 --lookback 10`。已标准化因子可用 `--no-zscore`（仍截断±5）。确认市场状态T日收盘可得后使用 `--state-lag 0`。

重新生成市场状态（训练截止日期变更时也须执行）：
```bash
python prepare_state.py monitor.zip
# 默认从 root 读取 monitor.zip、dates.npy、factor_trade_dates.npy，输出到 root/market_state
```

## 模型与缺失
价量632维（tick/snap/day）走20日Transformer，基本面预期132维（fund/con）走当日行业图注意力；排除含义不明的sjk003。两域各追加一个有效因子覆盖率特征，输入633/133维。同行业分块多头点积注意力为GAT变体，不是原始加性GAT。全空节点剔除，历史全空价量日采用padding mask，部分缺失截面标准化后填零。全空基本面节点不参与同行业聚合；未知行业仅自连接。标签缺失只屏蔽损失/评价，不筛选节点。四组模型共享Backbone，分别为base/concat/film/moe；moe_static为额外静态门控对照。

## 样本与输出
默认2016—2020训练，2021验证，2022—2024测试；跨分割边界标签purge。训练按完整交易日截面，梯度累积。输出 outputs/<model>/alpha.npy、alpha_dates.npy、alpha_ticks.npy、daily_metrics.csv、metrics.csv、best_model.pt、train_log.csv、config.json；MoE另存gate_weights.npy。alpha保留原始股票轴，无效位置NaN。

## 验证及限制
合成数据四模型CPU端到端测试通过（见test_log.txt），真实市场状态两个滞后版本读取与对齐通过。真实signal.bin未上传，历史行业数据缺失，真实训练、GPU显存/速度与收益效果未验证。市场状态原始生成公式和VWAP收益日期定义仍需核实。大矩阵按窗口重复读盘可能受磁盘带宽限制。
