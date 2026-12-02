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


def main(argv=None):
    """通过工厂函数创建因子，兼容本地及数据库数据源。

    工厂必须是无参函数，返回已配置数据源与默认参数的因子实例。
    例：python -m CalcAlpha.base.run --factory my_factor:create_factor
    """
    import argparse
    import importlib
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", required=True, help="因子工厂，格式为 module:function")
    parser.add_argument("--start", help="开始日期，含当日")
    parser.add_argument("--end", help="结束日期，含当日")
    parser.add_argument("--params", default="{}", help="临时参数覆盖，JSON 对象")
    parser.add_argument("--save", action="store_true", help="保存计算结果")
    parser.add_argument("--output-dir", type=Path, help="factor_pool 目录")
    parser.add_argument("--output-name", help="输出文件名，不含扩展名")
    parser.add_argument("--overwrite", action="store_true", help="允许更新已有文件")
    args = parser.parse_args(argv)
    if args.save and args.output_dir is None:
        parser.error("--save 需要 --output-dir")
    try:
        overrides = json.loads(args.params)
    except json.JSONDecodeError as exc:
        parser.error(f"参数 JSON 无效：{exc}")
    if not isinstance(overrides, dict):
        parser.error("--params 必须为 JSON 对象")
    module, separator, function = args.factory.partition(":")
    if not separator or not module or not function:
        parser.error("--factory 格式应为 module:function")
    factory = getattr(importlib.import_module(module), function)
    factor = factory()
    with factor.source:
        dates, _, path = run_history(
            factor, args.start, args.end, overrides=overrides or None,
            save=args.save, output_dir=args.output_dir,
            output_name=args.output_name, overwrite=args.overwrite, collect=False,
        )
    print(f"完成 {len(dates)} 个交易日的计算；保存路径：{path}")


if __name__ == "__main__":
    main()
