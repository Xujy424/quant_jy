# DeepAlpha：离线派生数据 + 通用面板读取

## 使用方式

- `data/prepare.py`：直接运行，生成 `ROOT/prepared_flat_groups`，不覆盖原缓存。
- `config.py`：设置数据路径、模型和训练参数；默认5日标签、CCC损失。
- `main.py` / `main_rolling.py`：固定划分 / 滚动训练，按最小 valid loss 恢复最佳权重。
- `backtest.py`：使用原始1日VWAP收益，按日期、股票代码匹配紧凑 Alpha。
- `smoke_test.py`：CPU合成数据回归测试。

依赖 NumPy、pandas、PyTorch（建议2.4+），回测绘图需 matplotlib。确认 prepare 顶部原始数据路径及 dtype。Monitor 直接从 `LOCAL_ROOT/median_variables/monitor` 读取；在完整 Local 历史上滚动标准化后与 Signal 同日对齐。行业按日期、股票代码匹配。原始 Signal/VWAP 按完整轴 mmap，排除预留空位，再生成紧凑面板。原有 Signal、Label、State、Industry 的数值计算口径均未改变。

## 数据协议

Metadata 只有 `features`、`labels`、`masks` 三个顶层字段。公共轴 `dates.npy`、`ticks.npy`、`stock_ids.npy` 独立保存；`masks.active` 是统一的当日有效股票池，不作为模型输入。原始 dtype、shape 从 NPY 获取。`processing`、`source`、`names` 为可选研究追溯信息，`fit_end` 用于检查训练边界。

```json
{
  "features": {
    "pv": {"file": "pv.npy", "scope": "stock"},
    "fund": {"file": "fund.npy", "scope": "stock"},
    "industry": {"file": "industry.npy", "scope": "stock"},
    "state": {"file": "state.npy", "scope": "market", "fit_end": "2019-12-31"},
    "industry_fund_groups": {"file": "industry_fund_groups", "scope": "cross_section", "layout": "groups"}
  },
  "labels": {"5": {"file": "label_5d.npy", "execution_lag": 1}},
  "masks": {
    "active": {"file": "active.npy", "scope": "stock"},
    "pv": {"file": "pv_valid.npy", "scope": "stock"},
    "fund": {"file": "fund_valid.npy", "scope": "stock"},
    "pv_fund": {"file": "pv_fund_valid.npy", "scope": "stock"}
  }
}
```

`layout` 默认 `dense`。读取规则：

| layout/scope | 存储 | window=1 | window=L>1 |
|---|---|---|---|
| dense/stock | [T,N,*S] | [n,*S] | [n,L,*S] |
| dense/market | [T,*S] | [*S] | [L,*S] |
| groups/cross_section | CSR式三数组 | tuple[LongTensor] | 不支持 |

n 是当天 active 股票数量，S 是任意尾部维度，可以为空。Mask 为 bool，stock/market 的窗口取数规则与密集特征相同，输出名称 `<name>_valid`。`windows` 与 `masks` 独立声明窗口，Dataset 的 lookback 为两者的最大窗口。`dims` 只包含密集特征的维度（标量1、向量长度、高维 tuple）。Label 保留 NaN，Loss 动态筛选有效标签；不按未来收益筛选预测股票。

### 离线派生数据

`prepare_derived(out, meta)` 生成 `pv_fund_valid.npy`（PV/Fund 有效性并集），不展开历史窗口；以及 `industry_fund_groups`。后者只分组当日 active 中行业编码 >=0、Fund 有效的节点，按行业码升序、组内原截面顺序排列。原始 `industry.npy` 仍作为独立可选 Feature 保留。

`layout=groups` 的 `file` 是文件名前缀，对应 `<file>_indices.npy`、`<file>_group_ptr.npy`、`<file>_day_ptr.npy`。对日期 t，分组号为 `range(day_ptr[t], day_ptr[t+1])`；每组 i 的节点为 `indices[group_ptr[i]:group_ptr[i+1]]`。节点索引是当天 active 截面中的相对位置，**不能更换 active 或节点准入规则后继续使用旧分组**；必须重新生成对应分组。支持空组日期、单节点组。每个节点只存索引，不存 N×N 邻接矩阵，不用 pickle。该格式可复用于其他预先确定的截面分组，不能直接表达任意动态图、重叠边权图或历史组窗口。

## 模型声明与取数

```python
# Transformer + GAT
return dict(windows={'pv': lookback, 'fund': 1, 'industry_fund_groups': 1},
            masks={'pv': lookback, 'fund': 1})
# GRU
return dict(windows={'pv': lookback, 'fund': lookback},
            masks={'pv_fund': lookback})
```

State 按模型需求增加到 windows。Dataset 不再接收 `padding`、`cpu_features`、`prepare_input`。`sample_info()` 只获取股票索引、Mask、已整理的分组与 Label；`sample()` 补充密集特征。DataLoader 将密集特征按日期块 mmap、Pinned Memory 预取并缓存至 GPU；组索引按日切片并随 batch 传输。每个 Epoch 不再重新计算行业分组或联合有效性。模型只做布尔取反（单日窗口补上时间轴）得到 padding，不再组合多份 Mask。原 GRU 隐层时序整理、Transformer 全遮罩保护、Attention 等保持不变。训练、损失和回测接口不变。

## 复用已有紧凑缓存（推荐）

如果已有 `prepared_flat_compact`，不需要重算 Signal。停止使用该缓存的训练进程，在工程根目录运行以下 Python 代码。它只生成新增四个 NPY（联合 Mask + 三个组索引文件），备份并更新 metadata。已有三域 compact 缓存必须与此前确定的 Signal/Label/Industry/State 口径一致；未压缩的旧缓存建议直接运行新版 prepare。

```python
import json
from pathlib import Path
from data.prepare import ROOT, prepare_derived

root = ROOT / 'prepared_flat_compact'
p = root / 'metadata.json'
original = p.read_text(encoding='utf-8')
meta = json.loads(original)
if 'industry_fund_groups' not in meta['features']:
    with (root / 'metadata.before_groups.json').open('x', encoding='utf-8') as f:
        f.write(original)
    prepare_derived(root, meta)
    tmp = root / 'metadata.tmp'
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(p)
```

然后在 config.py 将 `data_dir` 指向 `ROOT / 'prepared_flat_compact'`。若迁移中断，保留备份，检查新派生文件后再重新生成；不要在训练正在读取时改写缓存。若重新运行完整 prepare，则使用默认新路径 `prepared_flat_groups`。已有模型输出目录不会自动覆盖，重跑请设置新的 `Config.output`。

## 测试范围

`python smoke_test.py` 验证预留空位清理、索引对齐、Label Z-score、联合 Mask、所有日期预计算组与原即时分组一致、空分组、单日窗口、7模型前向与固定训练、任意尾部维度及独立市场 Mask、CPU逐日与CPU模拟分块逐值一致、滚动最佳权重接续及原始1日VWAP回测对齐。新旧工程在同一 CPU 合成测试中，训练日志的损失和评估指标一致。尚未在真实服务器或 CUDA 环境测量显存和吞吐量。
