import numpy as np

dates = np.load("D:\\3. projects\\sjk\\factor_data\\factor_trade_dates.npy",allow_pickle=True)
ticks = np.load("D:\\3. projects\\sjk\\factor_data\\stock_tick.npy",allow_pickle=True)
factor_name = np.load("D:\\3. projects\\sjk\\factor_data\\factor_name.npy",allow_pickle=True)
signal = np.memmap("D:\\3. projects\\sjk\\factor_data\\signal.bin", dtype=np.float32, mode="r", shape=(len(dates),len(factor_name),len(ticks)))
print(signal)