import numpy as np
from pathlib import Path
import os



_LINUX_ROOT = Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk')
_WINDOWS_ROOT = Path("Z:/stock/model_input/sjk")
ROOT = Path(
    os.environ.get(
        "RESEARCH_DATA_ROOT",
        _WINDOWS_ROOT if os.name == "nt" else _LINUX_ROOT,
    )
)
dates = np.load(ROOT / "factor_trade_dates.npy", allow_pickle=True)
ticks = np.load(ROOT / "stock_tick.npy", allow_pickle=True)
factor_name = np.load(ROOT / "factor_name.npy", allow_pickle=True)
print(len(dates), len(factor_name), len(ticks))
signal = np.memmap(ROOT / "signal.bin", dtype=np.float32, mode="r", shape=(len(dates), len(factor_name), len(ticks)))
#print(signal)

factor_ic = np.memmap(ROOT / "factor_ic.bin", dtype=np.float32, mode="r", shape=(len(dates), len(factor_name)))
print(factor_ic.shape)
