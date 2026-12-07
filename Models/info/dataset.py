import numpy as np

root = r'/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk'
dates = np.load(root + "/factor_trade_dates.npy", allow_pickle=True)
ticks = np.load(root + "/stock_tick.npy", allow_pickle=True)
factor_name = np.load(root + "/factor_name.npy", allow_pickle=True)
print(len(dates), len(factor_name), len(ticks))
signal = np.memmap(root + "/signal.bin", dtype=np.float32, mode="r", shape=(len(dates), len(factor_name), len(ticks)))
print(signal)