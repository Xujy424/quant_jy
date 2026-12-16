"""截面因子整体表现：超额收益、覆盖率、换手率及分年统计。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if __package__:
    from ..base import maths as m
    from .formatting import format_table, PERFORMANCE_PERCENT
else:
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from SingleFactorTest.base import maths as m
    from SingleFactorTest.perform.formatting import format_table, PERFORMANCE_PERCENT


def basic_info(
        base, 
        construction="longshort", 
        num_groups=10,
        group_numbers=(10, 1), 
        domain="universe", 
        name='equal',
        horizon=1,
        normalization="equal",
    ):
    """计算组合远期超额收益、覆盖率和换手；多日周期使用非重叠持有窗口。
    Params: 
        base: FactorBase实例；
        construction: longshort/long/short；
        group_numbers: 多头和空头组号；
        domain/name: 分组域及名称。
    Return: 
        含 excess_return、coverage、turnover 的日频 DataFrame。
    """
    if not hasattr(base, "alpha"):
        base.process_alpha()
    if not hasattr(base, "benchmark"):
        base.cal_benchmark()
    name = (name or "equal") if domain == "universe" else str(int(name)) if domain == "industry" else name

    base.cal_groups(
        num_groups=num_groups, domain=domain, name=name, horizon=horizon
    )
    benchmark_daily = base.benchmark["ret"][domain][name].reindex(base.dates)
    benchmark_ret = pd.Series(
        m.forward_returns(benchmark_daily.to_numpy()[:, None], horizon=horizon, start=2)[:, 0],
        index=base.dates,
    )
    group_returns = base.group_returns[horizon]
    if construction == "longshort":
        long_mask = base.group_codes.eq(group_numbers[0])
        short_mask = base.group_codes.eq(group_numbers[-1])
        long_count = long_mask.sum(axis=1).replace(0, np.nan)
        short_count = short_mask.sum(axis=1).replace(0, np.nan)
        excess = group_returns[f"G{group_numbers[0]}"] - group_returns[f"G{group_numbers[-1]}"]
        holds = long_mask.div(long_count, axis=0).fillna(0) - short_mask.div(short_count, axis=0).fillna(0)
    elif construction == "long":
        long_mask = base.group_codes.eq(group_numbers[0])
        long_count = long_mask.sum(axis=1).replace(0, np.nan)
        excess = group_returns[f"G{group_numbers[0]}"] - benchmark_ret
        holds = long_mask.div(long_count, axis=0).fillna(0)
    elif construction == "short":
        short_mask = base.group_codes.eq(group_numbers[-1])
        short_count = short_mask.sum(axis=1).replace(0, np.nan)
        excess = benchmark_ret - group_returns[f"G{group_numbers[-1]}"]
        holds = short_mask.div(short_count, axis=0).fillna(0)
    else:
        raise ValueError("construction 必须为 longshort、long 或 short")

    if normalization == "factor":
        def leg(group):
            raw = base.alpha.abs().where(base.group_codes.eq(group), 0).fillna(0)
            return raw.div(raw.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        long_w, short_w = leg(group_numbers[0]), leg(group_numbers[-1])
        future = base.labels[horizon]
        long_ret = (long_w * future).sum(axis=1, min_count=1).where(long_w.sum(axis=1).gt(0) & ~(long_w.gt(0) & ~np.isfinite(future)).any(axis=1))
        short_ret = (short_w * future).sum(axis=1, min_count=1).where(short_w.sum(axis=1).gt(0) & ~(short_w.gt(0) & ~np.isfinite(future)).any(axis=1))
        if construction == "longshort":
            holds, excess = long_w - short_w, long_ret - short_ret
        elif construction == "long":
            holds, excess = long_w, long_ret - benchmark_ret
        else:
            holds, excess = short_w, benchmark_ret - short_ret
    elif normalization != "equal":
        raise ValueError("normalization must be equal or factor")

    if horizon > 1:
        holds = holds.loc[base.report_start:].iloc[::horizon]
        excess = excess.reindex(holds.index)
    turnover = holds.sub(holds.shift(1).fillna(0)).abs().sum(axis=1) / (holds.shift(1).fillna(0)).abs().sum(axis=1) / 2  # 单边换手

    universe = base.fields['tradable_t'].eq(1)
    coverage = (np.isfinite(base.alpha) & universe).sum(axis=1).div(
        universe.sum(axis=1).replace(0, np.nan)
    )

    result = pd.DataFrame({"excess_return": excess, "coverage": coverage.reindex(excess.index), "turnover": turnover})
    result.attrs["horizon"] = horizon
    return result


def plot_basic_info(basic_info, start):
    """绘制超额累积收益、因子覆盖率和因子换手率时序。
    """
    res = basic_info.loc[start:]

    fig, ax = plt.subplots(figsize=(12, 5))
    (1 + res.excess_return.fillna(0)).cumprod().sub(1).plot(ax=ax, label="超额累积收益")
    right = ax.twinx()
    res[["coverage", "turnover"]].plot(ax=right, alpha=.7)
    ax.legend(loc="upper left")
    right.legend(loc="upper right")
    fig.tight_layout()
    return fig


def table_yearly_performance(basic_info, start):
    """计算最近六个自然年及Overall的超额收益统计。

    Params: base: FactorBase实例；construction: 构建方式；group_numbers: 多空组号；domain/name: 分组域及名称。
    Return: 年份为行、指标为列的统计 DataFrame。
    """
    res = basic_info.loc[start:]
    periods = m.periods(res.index, years=5)
    result = pd.DataFrame({
        year: m.performance(res.excess_return.loc[mask], res.turnover.loc[mask], annual_days=252 / basic_info.attrs.get("horizon", 1))
        for year, mask in periods.items()
    }).T
    return format_table(result, percent=PERFORMANCE_PERCENT)


def table_monthly_return(basic_info, start):
    """计算最近六个自然年逐月的超额累计收益。
    """
    returns = basic_info.loc[start:].excess_return
    end_year = returns.index.max().year
    returns = returns.loc[returns.index.year >= end_year - 5]
    monthly = returns.groupby([returns.index.year, returns.index.month]).apply(
        lambda values: (1 + values).prod(min_count=1) - 1
    )
    result = monthly.unstack().reindex(
        index=range(end_year - 5, end_year + 1), columns=range(1, 13)
    )
    result.columns = [f"{month}M" for month in result.columns]
    return format_table(result, percent=result.columns)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from SingleFactorTest.base.create_base import create_base

    base = create_base()

    result = basic_info(
        base, 
        num_groups=10, 
        group_numbers=(10,1),
        domain='universe', 
        construction='longshort',
        name=None,
    )
    fig = plot_basic_info(result, base.report_start)
    yearly = table_yearly_performance(result, base.report_start)
    monthly = table_monthly_return(result, base.report_start)
    print("Yearly performance:")
    percent_columns = ["annual_return", "annual_vol", "max_drawdown", "turnover"]
    print(yearly.to_string(formatters={
        column: lambda value: f"{value:.2%}" for column in percent_columns
    } | {"sharpe": lambda value: f"{value:.2f}"}), flush=True)
    print("Monthly excess return:")
    print(monthly.to_string(formatters={
        column: lambda value: f"{value:.2%}" for column in monthly.columns
    }), flush=True)
    plt.show()
