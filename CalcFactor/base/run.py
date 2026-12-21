"""历史因子计算入口：只计算，或直接更新本地 factor_pool。"""
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from CalcFactor.base.core import factor_matrix



def run_history(
        factor, 
        start, end, *, 
        params=None, 
        save=False, folder="factor_pool", output_name=None
    ):
    """
        计算闭区间交易日，返回日期、结果（保存时为 None）、路径。
        保存时仅映射一次文件，不收集历史结果；
        文件不存在则创建，存在则更新所选日期，区间外数据保留。
    """
    axis = factor.axis
    start, end = np.datetime64(start, "D"), np.datetime64(end, "D")
    if np.isnat(start) or np.isnat(end) or start > end:
        raise ValueError("日期范围无效")
    
    # 日期轴有序，二分定位边界，无需扫描全轴或构造日期掩码。
    left, right = np.searchsorted(axis.trade_dates, start), np.searchsorted(axis.trade_dates, end, side="right")
    dates = axis.trade_dates[left:right]
    if not len(dates):
        raise ValueError("指定范围内没有交易日")
    
    path = Path(factor.localdata.root) / factor.localdata.asset / folder / f"{output_name or factor.name}.bin" if save else None
    storage = factor_matrix(path, axis) if save else nullcontext()
    with storage as matrix: # 两种模式共用同一个写入循环；保存模式使用文件视图，不复制历史矩阵。
        output = matrix[left:right, :axis.tick_count] if save else np.empty((len(dates), axis.tick_count), dtype=np.float32)
        try:
            for i, day in enumerate(tqdm(dates, desc=factor.name, unit="day", miniters=1)):
                output[i] = factor(day, params=params)
            result = None if save else output
        finally:
            del output
    return dates, result, path


if __name__ == "__main__":
    # 在 IDE 直接运行；替换因子实例即可计算自己的因子。
    from GetData import DataPool
    from CalcFactor.base.example import Momentum, MomentumParams

    ROOT = Path("Z:/")
    START_DATE = "2021-01-01"
    END_DATE = "2026-09-30"
    PARAMS = MomentumParams(window=60)
    SAVE = False
    FOLDER = "factor_pool"
    OUTPUT_NAME = "momentum_60"

    with DataPool(ROOT, asset="stock") as pool:
        factor = Momentum(MomentumParams(), localdata=pool)
        dates, values, path = run_history(
            factor, START_DATE, END_DATE, params=PARAMS, save=SAVE,
            folder=FOLDER, output_name=OUTPUT_NAME,
        )
    print(f"完成 {len(dates)} 个交易日的计算；保存路径：{path}")
