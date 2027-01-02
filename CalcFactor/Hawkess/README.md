# Hawkess factor families

Each family script accepts its related variants through `main(metric=..., side=...)`.
The default date range in each `__main__` block is an example; production runs use
the same `run_history`/`factor_matrix` storage convention as other `CalcFactor` scripts.

| Script | Variants |
| --- | --- |
| `F01_order_intensity.py` | F1, F2 cross/net/share/weighted, F3, F4 decay and persistence |
| `F02_large_event.py` | O/T/C/R event families; A/K/M/V, M ratios/log/imbalance, infinite-horizon M |
| `F03_ofi.py` | OFI.D and normalized OFI.N |
| `F04_liquidity_flow.py` | F7 and F14–F19 daily liquidity/flow variants |
| `F05_large_activity.py`, `F06_large_inventory.py` | F17.NETL activity pressure and order-ID passive inventory |
| `F07_order_lifecycle.py` | F20 G/OPP/REV excitation and CASH/FILL/CXL/QF/QC order rates |
| `F08_recovery.py` | F21 recovery, withdrawal, finite-window and amount variants |
| `F09_composite.py` | F22.ORIG/CORR/BASE |
| `F10_quality_efficiency.py` | F8, F9, F25, FQ |
| `F11_price_transmission.py` | F10, F23, F24, F27, F28 |
| `F12_price_absorption.py` | F26 original and normalized absorption variants |
| `F13_size_price.py` | F29, F30, F31 size-split price response variants |
| `F14_price_magnitude.py` | J.B/J.S/J.D |

For example, `F02_large_event.main(family="T", metric="M", side="D")`
calculates the large-trade amount-response difference. The event family and metric
choices are validated by the factor class.

Each row is one distinct factor logic module. Sibling report IDs that use the
same formula are exposed as parameters within that module. Factor classes
inherit `CalcFactor.base.core.FactorBase` directly. `runtime.py` composes the
shared L2 reader and Hawkes fit cache; `events.py` and `hawkes.py` provide the
data and math routines. The complete report-ID mapping and formula caveats are
in `FACTOR_MAP.md`.

F01 order-flow variants use one exchange-wide order-array load per day by
default to avoid rescanning the same parquet row groups. Set
`HAWKESS_BATCH_SIZE=2048` to reduce peak memory, or another integer to choose a
batch size; threaded fitting is enabled with the exchange-wide array mode.
`HAWKESS_WORKERS` sets its worker count (default 4). For the tested F1 day,
exchange-wide loading peaked near 14 GB.
When Numba is installed, `hawkes.py` JIT-compiles the two-type state recursion
and likelihood gradient; without Numba it falls back to the NumPy/Python path.

F01 可通过 `main(start=..., end=..., gpus=(0, 2, 4, 6))` 指定 CUDA 卡，
或修改脚本 `__main__` 下的 `gpus` 后直接运行。日期按交易日数量均分，
每卡依次处理自己的连续窗口。GPU 路径需要支持 CUDA 的 PyTorch，Numba 用于加速事件状态递推。
F1–F3 的二维模型使用 GPU 批量拟合，F4 的单变量模型沿用 CPU 拟合。

F03 的 OFI 也通过同一二维 GPU 拟合入口计算。其他含 Hawkes 拟合的脚本
可通过 `main(gpus=(...))` 复用日期窗口调度，其现有求解路径仍在 CPU 上运行。
F05 和 F06 的 Polars 聚合沿用原入口。
