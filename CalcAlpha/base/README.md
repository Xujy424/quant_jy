# 因子计算框架

- core.py：DataSource.fetch 取数，FactorBase.compute 计算。
- run.py：历史计算主入口，支持临时参数和可选保存。
- example.py：DataPool 动量因子示例。

## 主入口
在项目根目录运行：
```powershell
python -m CalcAlpha.base.run --factory my_factor:create_factor --start 2021-01-01 --end 2026-09-30
```
my_factor 模块中的 create_factor() 是无参工厂函数，返回已配置数据源和默认参数的 FactorBase 实例。运行结束会关闭数据源，请按连接所有权实现 close。

临时参数：--params '{"window":60}'
保存：--save --output-dir Z:/stock/factor_pool --output-name momentum_60
更新已有文件：追加 --overwrite，仅更新所选日期。

## Python 调用
```python
from CalcAlpha.base.run import run_history
from CalcAlpha.base.example import Momentum, MomentumParams, MomentumSource

with MomentumSource(pool, owns_pool=False) as source:
    factor = Momentum(source, MomentumParams())
    dates, values, path = run_history(
        factor, "2021-01-01", "2026-09-30",
        overrides={"window": 60},
        save=False,
    )
```

DataPool 从实际项目导入，框架不绑定旧工程。输出矩阵格式与原 backtest 一致：完整日期轴×完整股票轴的 float32 .bin，预留位置为 NaN。collect=False 避免在内存中收集整段历史结果。

数据库数据源继承 DataSource，提供 axis 与 fetch；compute 返回与 axis.ticks 对齐的一维数组。axis 需提供 trade_dates、ticks、tick_count、full_dates、full_ticks、date_position。有效日期与股票须为完整轴的连续前缀。取数应保证时点可得性，缓存键包含影响取数的参数。

参数建议采用冻结 dataclass 并校验合法性。保存时必须指定 output_dir；同一文件不支持并发写入，失败前已写入的数据会保留。已有文件只校验大小，调用方须保证轴顺序一致。
