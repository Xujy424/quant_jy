# baseline 滚动增量缓存版

基于严格等价版。保持原目录，备份后覆盖 CalcAlpha/baseline。仅改动三个生产模块：公共滚动缓存、树模型调度、LightGBM 分箱。没有新生产文件或额外依赖。

## 使用

```bash
CUDA_VISIBLE_DEVICES=4 python -u CalcAlpha/baseline/cal_weight/tree_weight/lightgbm_weight.py
```

脚本入口启用 `bin_cache_windows=4`，输出 `sjk_lightgbm_cache`，避免覆盖原因子。函数 `calculate_weight(...)` 默认 `bin_cache_windows=1`（原独立分箱），显式设置大于 1 即启用分组缓存。使用空闲卡号；多卡仍使用原有 `gpu_devices=(...)` 和可选本地 `cache_dir`。缓存模式要求候选具有同一 Dataset 分箱参数、`candidate_workers=1`，其余超参数保持原样。

## 设计

1. 单卡：按一组滚动窗口准备逐日 X/Y（同一套股票池、去极值、标准化和标签），跨组复用重叠日期、后台预取下一组新增日期。仅保留当前组历史和下一组新增样本，不写全历史临时数据。
2. 多卡：原有只读 mmap 样本共享；以完整分箱组分配连续窗口，各进程独立 Dataset 和 GPU，避免组被切开而重复构建。
3. 首窗口训练样本独立构建 LightGBM reference；以其分箱规则编码组内 Train/Valid 所需日期为一个原生 Dataset。仅用占位标签，后续日期不参与参考分箱拟合。
4. 每窗口从原生 Dataset 选择当前训练、验证、Refit 所需行，覆盖真实标签和基于本窗口样本数计算的每日等权权重。样本顺序、训练目标、早停、候选比较、预测等保持原逻辑。组内不再根据浮点样本重复拟合分箱；每组结束释放旧 Dataset。LightGBM Dataset 不能通过公开 API 原地删除/追加行，因此不是全历史永久增量编码，每个新组会更新参考分箱。
5. 原来的分箱模式仍可使用（`bin_cache_windows=1`），包括原 Refit 的独立分箱；XGBoost、CatBoost、线性模型不启用分组。

**重要：** 同一固定分箱映射下，从缓存选择行与重新编码相同样本等价；跨窗口固定分箱不保证与逐窗口独立拟合分箱的树和预测完全一致，Refit 也使用组内固定映射。没有改变 MSE 建树目标、CCC/IC 验证或样本范围。该分组编码针对已有历史数据的离线滚动研究；实时运行不能提前编码尚未产生的日期。本版本采用预先确定的因果分组规则，不使用未来数据拟合分箱边界。建议对独立分箱和缓存分箱的真实样本外 CCC、IC、重要性及速度进行对照。组内原生 Dataset + reference + 当前子集及后台预取增加内存/显存占用；内存不足时先把组大小设为 2，而不是提高组大小。

## 已保留的严格优化

- 原始数据只读 mmap，读文件时检查实际尺寸和 dtype；日度样本只处理一次。
- 原线性 Gram/XY、聚合和求解保持原计算顺序；有效股票判定使用布尔矩阵计算；树的缓存索引和有效股票判定优化。
- 等权/ICIR 默认按 16 天分块，降低峰值内存。
- XGBoost、CatBoost 训练脚本与严格版完全一致；所有原模型参数、截面数学逻辑、窗口和标签保持不变。
- 不引入额外的分箱近似、重写 CUDA 内核或全历史固定分箱。

## 日志及验证

`bin_cache_build` 是组首次参考分箱及缓存编码时间；`bin_cache_subset` 是每窗训练/验证子集建立时间；`refit_collect+bin` 包含 Refit 子集；`train+valid`、`refit_train`、`prepare_wait`、`test` 保留。比较端到端耗时时需纳入组初始化与内存开销，不能只看子集耗时。

```bash
# CPU 回归（无 LightGBM 时明确跳过原生测试）
python CalcAlpha/baseline/smoke_test_tree.py
# 真实 CUDA 原生子集 vs 同一 reference 直接编码
CUDA_VISIBLE_DEVICES=4 python CalcAlpha/baseline/smoke_test_tree.py --cuda
```

本地合成测试覆盖 20 种滚动窗口设置（逐日准备次数与原样本日期一致）、160 种分组调度范围测试、单卡分组原始缓存与只读 mmap、空日期、组末尾不足完整组、训练/验证/Refit 行顺序、标签、每日等权权重、分箱 reference 仅首窗训练集及缓存构建次数、样本外预测。当前环境无原生 LightGBM、CUDA、真实因子库；原生训练验证及真实速度尚未完成。CPU/CUDA smoke 原生测试可在服务器进一步比较固定 reference 下缓存子集与重新编码的预测和 gain。
