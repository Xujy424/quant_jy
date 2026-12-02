"""历史因子计算主入口；支持仅计算或保存到 factor_pool。"""
from pathlib import Path
import re
import numpy as np


def run_history(factor, start=None, end=None, *, params=None, overrides=None,
                save=False, output_dir=None, output_name=None, overwrite=False,
                collect=True):
    """返回交易日期、结果矩阵（或 None）以及保存路径（或 None）。

    output_dir 指向 root/asset/factor_pool。完整轴矩阵只映射一次。
    overwrite=True 允许更新已有文件的所选日期，保留区间外数据。
    collect=False 可避免在内存中收集全部结果。
    调用方负责管理数据源生命周期；失败前已写入的日期会保留。
    同一文件不支持并发写入。
    """
    if params is not None and overrides is not None:
        raise ValueError("params 与 overrides 不能同时传入")
    active = factor.override(**overrides) if overrides is not None else params
    axis = factor.source.axis
    dates = np.asarray(axis.trade_dates, dtype="datetime64[D]")
    lo = np.datetime64(start, "D") if start is not None else dates[0]
    hi = np.datetime64(end, "D") if end is not None else dates[-1]
    if np.isnat(lo) or np.isnat(hi) or lo > hi:
        raise ValueError("日期范围无效")
    positions = np.flatnonzero((dates >= lo) & (dates <= hi))
    if not len(positions):
        raise ValueError("指定范围内没有交易日")
    path = matrix = None
    if save:
        if output_dir is None:
            raise ValueError("保存时必须指定 output_dir")
        name = output_name or factor.name
        if not re.fullmatch(r"[\w.-]+", name) or name in {".", ".."}:
            raise ValueError("输出名称只能包含字母、数字、下划线、点和连字符")
        path = Path(output_dir) / f"{name}.bin"
        shape = (len(axis.full_dates), len(axis.full_ticks))
        exists = path.exists()
        if exists and not overwrite:
            raise FileExistsError(f"{path} 已存在，请更名或设置 overwrite=True")
        if exists and path.stat().st_size != int(np.prod(shape)) * 4:
            raise ValueError("已有矩阵大小与完整坐标轴不一致")
        path.parent.mkdir(parents=True, exist_ok=True)
        matrix = np.memmap(path, dtype=np.float32, mode="r+" if exists else "w+", shape=shape)
        if not exists:
            matrix[:] = np.nan
    result = np.empty((len(positions), axis.tick_count), dtype=np.float32) if collect else None
    try:
        for i, row in enumerate(positions):
            values = factor.calculate(dates[row], params=active)
            if result is not None:
                result[i] = values
            if matrix is not None:
                matrix[row] = np.nan
                matrix[row, :axis.tick_count] = values
    finally:
        if matrix is not None:
            matrix.flush()
            del matrix
    return dates[positions], result, path


def main(factor, *, start=None, end=None, overrides=None, save=False,
         output_dir=None, output_name=None, overwrite=False, collect=True):
    """执行已配置的因子，自动释放数据源，并返回历史计算结果。"""
    with factor.source:
        result = run_history(
            factor, start, end, overrides=overrides, save=save,
            output_dir=output_dir, output_name=output_name,
            overwrite=overwrite, collect=collect,
        )
    dates, _, path = result
    print(f"完成 {len(dates)} 个交易日的计算；保存路径：{path}")
    return result


if __name__ == "__main__":
    # IDE 直接运行本文件：在此处修改配置，无需命令行参数。
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    # 当前项目尚未提供 DataPool，暂时复用旧工程的只读接口。
    # 将来迁移 DataPool 后，只需替换此处导入及路径配置。
    DATA_PROJECT_ROOT = PROJECT_ROOT.parent / "research2workflow"
    sys.path.insert(0, str(DATA_PROJECT_ROOT))
    from ..GetData import DataPool
    from CalcAlpha.base.example import Momentum, MomentumParams, MomentumSource

    ROOT = Path("Z:/")
    START_DATE = "2021-01-01"
    END_DATE = "2026-09-30"
    PARAM_OVERRIDES = {"window": 60}  # None 表示使用因子默认参数。
    SAVE = False
    OUTPUT_DIR = ROOT / "stock" / "factor_pool"
    OUTPUT_NAME = "momentum_60"
    OVERWRITE = False  # 更新已有文件的所选日期时设为 True。

    # 替换下面的数据源与因子，即可运行自己的新因子。
    source = MomentumSource(DataPool(ROOT, asset="stock"), owns_pool=True)
    factor = Momentum(source, MomentumParams())
    dates, values, path = main(
        factor, start=START_DATE, end=END_DATE, overrides=PARAM_OVERRIDES,
        save=SAVE, output_dir=OUTPUT_DIR, output_name=OUTPUT_NAME,
        overwrite=OVERWRITE, collect=not SAVE,
    )


