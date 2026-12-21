# baseline(6) CUDA 滚动训练优化

## 运行方式
保持原目录结构，覆盖 CalcAlpha/baseline。原单卡入口及超参数保留。

```bash
CUDA_VISIBLE_DEVICES=4 python -u CalcAlpha/baseline/cal_weight/tree_weight/lightgbm_weight.py
```

单卡不额外写入磁盘缓存。可在入口参数中选填：
```python
gpu_devices=(2, 3, 4),             # 实际空闲物理卡号（或 GPU UUID）
cache_dir='/path/to/local_ssd',   # 临时缓存所在本地磁盘
prepare_workers=4,
candidate_workers=1,
# params 中 n_jobs 可独立测试 4/8/16/32；默认值维持原版
```
多卡使用 Python 3.11+ 的 spawn 进程，每个进程仅访问一张 GPU，逻辑 device_id=0。分配连续且独立的滚动窗口，主进程按日期合并预测、重要性、验证记录；各子进程不输出因子文件。每个日期训练用 X/Y 只处理一次，将样本以变长 FP32 mmap 存到临时目录；没有全历史分箱拟合，训练和验证样本仍按原窗口取用，测试集独立构建且不依赖标签。临时目录正常退出时自动清理；强制 kill 或异常系统退出可能留下临时缓存。磁盘容量上限约为 T × N × (F+1) × 4 字节，应预留足够空间，建议本地 SSD，避免慢速共享文件系统。多卡首次会先准备共享样本，不能直接将其耗时与单卡首窗口 prepare_wait 比较。

## 改动
- tree_weight/backbone.py：统一执行窗口、批量测试预测、可选多卡进程及共享只读 mmap；显式释放上一窗口预测器。
- tree_weight/lightgbm_weight.py：保留分箱、候选比较、每日等权 CCC/IC、早停和 Refit；延迟 import LightGBM，避免启动子进程前初始化 CUDA；Refit 直接保留 Booster 并释放 Dataset，避免文本序列化往返；选定轮数明确传给预测及重要性；默认关闭整树统计（tree_stats=True 可开启）。
- catboost_weight.py / xgboost_weight.py：统一返回协议（补齐 tuned_params），不改模型训练。
- smoke_test_tree.py：合成数据测试，不读取真实数据，CPU LightGBM 即可测试单进程及多进程链路。

日志：prepare_wait 仅为等待样本准备的墙钟耗时；shared_prepare 为多卡完整共享缓存构建；collect、binning、train+valid、refit_collect+bin、refit_train、test 独立记录。feval 只计 Python 回调内部数学计算，不含 LightGBM 内部预测及传输等待。fit 是包含上述训练环节的总时间，避免重复相加。

没有改动原截面分位数、标准化、股票池、标签、损失、分箱精度、窗口划分、原超参数；不采用全时期固定分箱、不降低验证频率、不关闭 Refit。没有引入未经 CUDA 验证的 GPU 预处理和并发 Dataset 构建。部分排序在本地合成矩阵实验中比原向量化 sort 慢，未替换。

## 验证
```bash
python CalcAlpha/baseline/smoke_test_tree.py
```
在合成数据上使用 LightGBM 4.7.0 CPU 测试，缓存样本、标签、每日权重、批量预测等价；新旧版本的最佳模型及预测一致（预测容差 1e-13，Refit 重要性因省去文本序列化有微小舍入差异，rtol=1e-6）；单进程和双进程结果、重要性、验证日志对应记录严格相同。未在真实 CUDA/L40 上验证速度及数值一致性。
