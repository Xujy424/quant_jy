# 因子计算
只继承 FactorBase，不再封装数据源。

## TSSUE / AFSUE

先运行 `python -m get_tmp_variables.net_profit`，按 ROE 相同的聚源 + PIT 流程生成
`stock/fundamental/profit/net_profit.bin`（累计归母净利润，元），以及季度拆分所需的
`events.parquet`。首次披露锁定，只允许窗口内首次有效补充；公告日严格早于交易日。
公司业绩预告使用利润上下限均值，不从增长率推算缺失利润。
分析师预测不在这里落盘；AFSUE 的 `fetch` 从朝阳永续查询并在内存缓存，实例需传入
朝阳永续 `connection`。`forecast_np` 从万元转换为元。真实库字段和单位仍需验证。

`TSSUEFactor(TSSUEConfig(), localdata=data)`：累计利润转单季利润 Q，令
`D[t] = Q[t] - Q[t-4]`，计算 `(D[t] - mean(D[t-8:t])) / std(D[t-8:t], ddof=1)`。
严格要求八个连续历史同比变化有效；缺失季度不跳过，分母为零时返回 NaN。

`AFSUEFactor(AFSUEConfig(), localdata=data)`：默认取公告前 90 个自然日内每家机构
最新的年度预测，报告日期和入库日期均须早于公告日。用预测横截面的均值 mu 和
样本标准差 sigma 计算 `(Q - w*mu)/(w*sigma)`，至少需要两家机构且 sigma > 0。
`variant=0` 时 w=1/4；`variant=1` 时取此前三个完整年度同季度利润占比的均值，
十二个历史单季利润未全部为正则回退到 1/4。90 日窗口是实现参数，不是研报原文规定。

两个因子均取当日已披露的最新报告期，在其公告时点匹配历史利润版本并锁定信号，
避免后来修订回填。采用日频最新报告期，不复刻兴业报告第 9 页的月末多报告期混合。
不进行排名或 tradable 过滤。批量 as-of 连接定位季度历史，事件信号按参数缓存，
避免每日重复回归/聚合。方正报告的预期惯性不属于这两个 SUE 的定义，未额外加入。

可直接运行 `python -m CalcAlpha.tssue` / `python -m CalcAlpha.afsue`；通过
`main(root=..., start=..., end=..., save=...)` 指定数据目录和计算范围。

- localdata：直接传入 DataPool，在 calculate 中通过 self.localdata.read(...) 使用。
- fetch(asof, params)：仅用于聚源等外部数据，默认返回 None，本地因子不必实现。
- calculate(asof, params, external=None)：计算因子，external 接收 fetch 返回的数据，可同时读取本地数据。
- __call__：依次调用 fetch、calculate，并校验输出形状；无预处理。

## 本地因子
参考 example.py：Momentum 只实现 calculate。
```python
with DataPool("Z:/", asset="stock") as localdata:
    factor = Momentum(MomentumParams(), localdata=localdata)
    values = factor("2026-09-30")
```

## 外部或混合因子
```python
class MyFactor(FactorBase):
    name = "my_factor"

    def fetch(self, asof, params):
        # 在此使用 self.connection 查询聚源；按 asof 限制可得数据。
        # 返回数组、表或字典均可，并保证股票对齐。
        ...

    def calculate(self, asof, params, external=None):
        # external 为外部查询结果；本地数据直接读取。
        close = self.localdata.read("d_essentials/close", asof)
        ...

factor = MyFactor(params, localdata=localdata, connection=connection)
```
所有因子都传入 localdata，统一使用 localdata.axis；即使数值完全来自聚源，也按该轴排列结果。连接和 DataPool 由调用方管理。基类校验输出长度，外部数据的股票代码映射须在因子中完成。

## 历史计算
单日计算并保存：`factor(asof, save=True)`。保存到 localdata.root / localdata.asset / factor_pool，文件不存在则创建，存在则更新当日。文件按完整轴保存，预留列补 NaN；返回值始终为有效股票数组。可通过 output_name 区分参数版本。

在 IDE 直接运行 run.py，修改底部因子、日期、参数和 SAVE。run_history(params=MomentumParams(window=60))
历史入口支持 params、save、folder、output_name。folder 默认为 factor_pool，output_name 默认为因子名。固定显示 tqdm；save=True 创建或更新文件，只写所选日期，区间外数据保留，返回日期、None、路径。save=False 不写文件，返回日期、结果矩阵、None。文件使用完整轴 float32，预留位置为 NaN。轴顺序须保持一致，不支持同文件并发写入，失败前写入的数据保留。
