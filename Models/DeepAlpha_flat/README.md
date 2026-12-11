# DeepAlpha：通用 Feature / Label / Mask 面板框架

## 使用方式

- `data/prepare.py`：直接运行，生成 `ROOT/prepared_flat_compact`，不覆盖原缓存。
- `config.py`：指定缓存、模型、训练参数和输出目录。默认5日标签、CCC损失。
- `main.py` / `main_rolling.py`：固定划分与滚动训练；仍按最小 valid loss 恢复最佳权重，滚动窗口接续该权重。
- `backtest.py`：保持原始1日VWAP收益回测，独立于训练Label。
- `smoke_test.py`：CPU合成数据回归测试，无需服务器原始数据。

需 NumPy、pandas、PyTorch（建议2.4+），回测绘图另需 matplotlib。运行前确认 prepare 顶部的 Local 轴与文件路径、行业 float32、Monitor float32 格式。Monitor 直接读取 `LOCAL_ROOT/median_variables/monitor` 中指定的 `.bin`，使用完整 Local 历史滚动标准化，再与 Signal 同日对齐；行业按日期、股票代码精确对齐。Signal / VWAP 的原始轴沿用 Signal 文件约定。

## 统一数据协议

`metadata.json` 只有 `features`、`labels`、`masks` 三个顶层字段。Feature 与 Mask 均声明 `file`、`scope`；Label 声明 `file`、`execution_lag`。可选 `names`、`processing`、`source` 用于研究追溯，`fit_end` 用于检查训练边界。原始 dtype 与 shape 来自 NPY，无需 `type` 字段。

```json
{
  "features": {
    "pv": {"file": "pv.npy", "scope": "stock"},
    "fund": {"file": "fund.npy", "scope": "stock"},
    "industry": {"file": "industry.npy", "scope": "stock"},
    "state": {"file": "state.npy", "scope": "market", "fit_end": "2019-12-31"}
  },
  "labels": {"5": {"file": "label_5d.npy", "execution_lag": 1}},
  "masks": {
    "active": {"file": "active.npy", "scope": "stock"},
    "pv": {"file": "pv_valid.npy", "scope": "stock"},
    "fund": {"file": "fund_valid.npy", "scope": "stock"}
  }
}
```

公共轴文件不属于特征：`dates.npy` [T]、`ticks.npy` [N]、`stock_ids.npy` [N]（新缓存为紧凑轴 `arange(N)`，保留旧 Dataset 接口）。原始 Signal/VWAP 按完整轴 mmap，剔除日期尾部占位和任意股票占位后再计算；日期中间有空位直接报错，避免不明确的远期收益对齐。预测输出使用紧凑股票轴，回测按日期与股票代码匹配原始收益。`masks.active` 为必需的公共股票池 [T,N]；其余 Mask 只按模型声明读取。当前 prepare 的 active 是 PV/Fund 有效性并集；其他数据集可按事前股票池口径生成 active。模型选择不同 Feature 不改变共享股票池。训练 Label 在 active 中有效收益截面标准化，NaN 不填充，不使用未来收益筛选预测节点。

| scope | NPY shape | window=1 | window=L>1 |
|---|---|---|---|
| stock | [T,N,*S] | [n,*S] | [n,L,*S] |
| market | [T,*S] | [*S] | [L,*S] |

`n` 为当日 active 数；`S` 可以为空（例如行业码）、向量或多维张量（例如筹码分布）。保留 PyTorch 支持的原始 NumPy dtype（如 float32、float64、int32、bool）。`feature_shapes` 提供原始尾部维度；`dims` 为兼容现有模型的简写：标量1、向量长度、高维 tuple。独立 Mask 为 bool，shape 对应 scope 的公共轴（stock: [T,N]；market: [T]）。声明的 Mask 以当日 `<name>_valid` 传入；Mask 不必与 Feature 同名。仅 `padding` 需要与已声明的同名个股 Feature/Mask 对应，且各 Feature 窗口相同；历史有效性取并集后反转生成 [n,L] 的 padding mask。`active` 不作为模型输入，也不需要在 input_spec 中声明。Label 有效性在 Loss 中通过 isfinite 动态判断。

## 模型按需声明输入

`models/__init__.py` 的 `input_spec()` 返回声明，主程序仍使用 `PanelDataset(..., **input_spec(...))`。

```python
# 混合模型：全部特征以同级注册方式声明
return dict(windows={'pv': lookback, 'fund': 1, 'industry': 1},
            masks=('pv', 'fund'), padding=('pv',), cpu_features=('industry',),
            prepare_input=prepare_hybrid_input)
# GRU：不读取行业或市场状态（gru_state 额外声明 state）
return dict(windows={'pv': lookback, 'fund': lookback},
            masks=('pv', 'fund'), padding=('pv', 'fund'))
```

`cpu_features` 与 `prepare_input` 是可选通用接口，仅当模型需 CPU 端组织少量数据时使用。回调接收当前日的有效性 mask、padding 及声明的 CPU 特征，不读取未来标签或其他大块特征。Hybrid 的行业分组在 `models/hybrid.py` 中完成：保留原始行业码，生成 `industry_groups`；未知行业及基本面无效节点不进入同行业注意力分组。Dataset/Loader 不包含 industry、state、pv、fund 等业务特判。DataLoader 只对其余请求特征做日期块缓存、预取和设备传输；CPU回调结果随 batch 传输。Model 仍统一 `model(x)`。

新增 feature 只需生成 NPY、注册 metadata、在模型中声明相应窗口。新的模型负责自己的业务逻辑，Trainer 不需要改。并非支持任意非面板数据结构（如不定长逐笔事件）；本协议要求共享日期轴及股票轴，其他维度固定且由模型自行解释。

## 旧缓存兼容与迁移（不压缩索引）

如需紧凑索引，请运行新版 prepare 生成 `prepared_flat_compact`，而非仅迁移 metadata。旧版 `prepared_flat_features` 仍可通过修改 Config.data_dir 继续使用。以下是更早的双域到三域 metadata 迁移方法，不会改变 NPY 索引或尺寸。下面代码针对上一版 features/labels 双域协议；确保 state 已同日对齐、行业已按日期和股票匹配。备份 metadata 后再修改。已迁移的三域缓存无需重复执行。

```python
import json
from pathlib import Path

p = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk/prepared_flat_features/metadata.json')
m = json.loads(p.read_text(encoding='utf-8'))
if 'masks' not in m:
    f = m['features']
    assert f['state']['lag'] == 0
    masks = {'active': {'file': 'active.npy', 'scope': 'stock'}}
    for k, v in f.items():
        if 'valid' in v:
            masks[k] = {'file': v.pop('valid'), 'scope': v['scope']}
        v.pop('type', None)
        for key in ('missing', 'alignment', 'lag'):
            if key in v:
                v.setdefault('processing', {})[key] = v.pop(key)
    # 保留原始 metadata，避免重复执行覆盖备份。
    with p.with_name('metadata.features_v1.json').open('x', encoding='utf-8') as out:
        out.write(p.read_text(encoding='utf-8'))
    p.write_text(json.dumps({'features': f, 'labels': m['labels'], 'masks': masks},
                            ensure_ascii=False, indent=2), encoding='utf-8')
```

如从更早的 v3 缓存迁移，先执行之前版本的双域协议转换，再执行上述转换。未对齐或仍滞后的旧缓存必须重新 prepare，不能只迁移 metadata。

已有预测输出不会被自动覆盖，训练输出目录必须不存在对应模型结果；需要重跑时修改 `Config.output`。

## 验证范围

`python smoke_test.py` 覆盖合成数据的日期与行业对齐、同日市场状态、Label 标准化、7模型前向与固定训练、CCC、额外多维/整数/布尔特征、独立 Mask 按需读取、active 文件名由 metadata 决定、CPU逐日与CPU模拟日期块缓存一致、滚动最优权重接续及样本外拼接。尚未实测真实服务器文件、CUDA/AMP 或显存吞吐。
