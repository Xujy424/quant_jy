"""跨行业或指数域的截面策略诊断。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if __package__:
    from ..base import maths as m
    from .formatting import format_table, PERFORMANCE_PERCENT
    from .overall_cross_section import basic_info
else:
    import sys
    from pathlib import Path
    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from v2.SingleFactorTest.base import maths as m
    from v2.SingleFactorTest.perform.formatting import format_table, PERFORMANCE_PERCENT
    from v2.SingleFactorTest.perform.overall_cross_section import basic_info


industry_to_id = {
    "商贸零售": 0, "轻工制造": 1, "汽车": 2, "美容护理": 3, "房地产": 4,
    "国防军工": 5, "通信": 6, "煤炭": 7, "交通运输": 8, "公用事业": 9,
    "机械设备": 10, "电力设备": 11, "环保": 12, "食品饮料": 13, "计算机": 14,
    "纺织服饰": 15, "家用电器": 16, "医药生物": 17, "钢铁": 18, "社会服务": 19,
    "有色金属": 20, "非银金融": 21, "综合": 22, "建筑装饰": 23, "农林牧渔": 24,
    "银行": 25, "传媒": 26, "基础化工": 27, "建筑材料": 28, "石油石化": 29, "电子": 30
}


def domain_table(base, domain="industry", construction="longshort", num_groups=10,
                 group_numbers=(10, 1), horizon=1):
    """绩效按非重叠 horizon 日窗口计算（含期末回撤），RankIC 使用报告期每日标签。"""
    if domain not in ("industry", "index"):
        raise ValueError("domain须为'industry'或'index'")
    masks = base.domain_masks[domain]
    names = list(masks) if domain == "index" else sorted(
        {str(int(code)) for code in masks.stack().dropna().unique()}
    )
    base.cal_labels((horizon,))
    labels = base.labels[horizon]
    original_alpha = base.alpha
    report_dates = original_alpha.loc[base.report_start:].index
    overall_alpha_mean = original_alpha.loc[report_dates].mean(axis=1)
    rows, curves = {}, {}

    try:
        for name in names:
            mask = masks[name].eq(1) if domain == "index" else masks.eq(int(name))
            base.alpha = original_alpha.where(mask)
            info = basic_info(base, construction, num_groups, group_numbers, domain, name, horizon).loc[base.report_start:]
            curves[name] = info["excess_return"]
            ret = info["excess_return"]
            stats = m.performance(ret, info["turnover"], annual_days=252 / horizon)
            domain_alpha_mean = base.alpha.loc[report_dates].mean(axis=1)
            stats["alpha_mean_diff"] = domain_alpha_mean.sub(overall_alpha_mean).mean()

            rankic = pd.Series(m.cross_ic(base.alpha.loc[report_dates], labels.loc[report_dates], True), index=report_dates)
            stats["rankIC"] = rankic.mean()
            stats["rankIC_IR"] = rankic.mean() / rankic.std() if rankic.std() > 0 else np.nan

            benchmark_daily = base.benchmark["ret"][domain][name].reindex(base.dates)
            benchmark = pd.Series(
                m.forward_returns(benchmark_daily.to_numpy()[:, None], horizon=horizon, start=2)[:, 0],
                index=base.dates,
            ).reindex(ret.index)
            var = benchmark.var()
            stats["benchmark_beta"] = ret.cov(benchmark) / var if var > 0 else np.nan

            codes = base.group_codes.reindex(ret.index)
            l = codes.eq(group_numbers[0]).astype(float)
            s = codes.eq(group_numbers[-1]).astype(float)
            l = l.div(l.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
            s = s.div(s.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
            holds = l - s if construction == "longshort" else l if construction == "long" else -s
            domain_mask = mask.reindex(ret.index).fillna(False)
            domain_holds = holds.where(domain_mask, 0)
            exposure = domain_holds.sum(axis=1)
            stats["domain_holding_weight"] = exposure.mean()
            stock_ret = labels.reindex(ret.index)
            holding_ret = pd.Series(m.weighted_returns(domain_holds, stock_ret), index=ret.index)
            stats["domain_holding_return"] = m.performance(holding_ret, annual_days=252 / horizon)["annual_return"]
            rows[name] = stats
    finally:
        base.alpha = original_alpha

    base.section_excess_returns = pd.DataFrame(curves)
    result = pd.DataFrame.from_dict(rows, orient="index").sort_values("sharpe", ascending=False, na_position="last")
    if domain == "industry":
        result = result.rename(index={str(code): name for name, code in industry_to_id.items()})
    return format_table(result, percent=PERFORMANCE_PERCENT, decimals=3)


def _barra_statistics(base, construction, num_groups, group_numbers):
    base.cal_groups(num_groups, "universe", "equal", horizon=1)
    codes = base.group_codes
    l = codes.eq(group_numbers[0]).astype(float)
    s = codes.eq(group_numbers[-1]).astype(float)
    l = l.div(l.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    s = s.div(s.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    holds = l - s if construction == "longshort" else l if construction == "long" else -s
    barra = base.fields["barra"]
    styles = list(barra)
    returns = basic_info(base, construction, num_groups, group_numbers, "universe", "equal")["excess_return"]

    correlations, exposures = {}, {}
    for style in styles:
        values = barra[style]
        correlations[style] = np.nanmean(m.cross_ic(base.alpha, values))
        exposures[style] = (holds * values).sum(axis=1).mean()

    barra_returns = getattr(base, "barra_returns", None)
    if barra_returns is None:
        barra_returns = base.cal_barra_ret()
    barra_returns = barra_returns.reindex(returns.index)
    pair = pd.concat([returns.rename("excess_return"), barra_returns.loc[:, styles]], axis=1).dropna()
    regression_betas = pd.Series(np.nan, index=styles)
    if len(pair) > len(styles) + 1:
        design = np.column_stack([np.ones(len(pair)), pair[styles].to_numpy()])
        coefficients, _, rank, _ = np.linalg.lstsq(design, pair["excess_return"].to_numpy(), rcond=None)
        if rank == design.shape[1]:
            regression_betas[:] = coefficients[1:]

    signal_table = pd.DataFrame({
        "alpha_barra_corr": pd.Series(correlations),
        "holding_exposure": pd.Series(exposures),
    })
    return_table = pd.DataFrame({
        "excess_return_beta": regression_betas,
        "barra_return": pair[styles].add(1).prod(min_count=1).sub(1),
        "beta_return_contribution": pair[styles].mul(regression_betas).sum(min_count=1),
    })
    base.barra_return_table = return_table
    return signal_table, return_table


def plot_barra_signal_exposure(base, construction="longshort", num_groups=10, group_numbers=(10, 1)):
    """绘制整体Signal beta和持仓Barra风格敞口。"""
    result = _barra_statistics(base, construction, num_groups, group_numbers)[0]
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(result))
    width = 0.36
    ax.bar(x - width / 2, result["alpha_barra_corr"], width,
           label="Signal beta", color="tab:blue")
    ax.bar(x + width / 2, result["holding_exposure"], width,
           label="Holding exposure", color="tab:orange")
    ax.set_xticks(x, result.index, rotation=45, ha="right")
    limit = np.nanmax(np.abs(result.to_numpy()))
    ax.set_ylim((-limit * 1.15, limit * 1.15) if np.isfinite(limit) and limit else (-1, 1))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title="Overall signal beta and holding exposure", xlabel="Barra style", ylabel="Value")
    ax.grid(axis="y", color="gray", alpha=0.2, linewidth=0.7)
    ax.legend(loc="best")
    fig.tight_layout()
    base.barra_section_table = result
    return fig


def plot_barra_return_beta(base, construction="longshort", num_groups=10, group_numbers=(10, 1)):
    """绘制超额收益回归 beta 和 Barra 风格累计收益。"""
    result = _barra_statistics(base, construction, num_groups, group_numbers)[1]
    fig, ax = plt.subplots(figsize=(13, 6))
    right = ax.twinx()
    contribution_axis = ax.twinx()
    contribution_axis.spines["right"].set_position(("outward", 65))
    x = np.arange(len(result))
    width = 0.25
    ax.bar(x - width, result["excess_return_beta"], width,
           label="Excess return beta", color="tab:red", alpha=.75)
    right.bar(x, result["barra_return"], width,
              label="Cumulative Barra return", color="tab:blue", alpha=.7)
    contribution_axis.bar(x + width, result["beta_return_contribution"], width,
                          label="Sum(beta x daily style return)", color="tab:green", alpha=.75)
    ax.set_xticks(x, result.index, rotation=45, ha="right")
    for axis, values in ((ax, result["excess_return_beta"]),
                         (right, result["barra_return"]),
                         (contribution_axis, result["beta_return_contribution"])):
        limit = np.nanmax(np.abs(np.asarray(values)))
        axis.set_ylim((-limit * 1.15, limit * 1.15) if np.isfinite(limit) and limit else (-1, 1))
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(title="Excess return beta and Barra return contribution", xlabel="Barra style",
           ylabel="Excess return beta")
    right.set_ylabel("Cumulative Barra return", color="tab:blue")
    right.tick_params(axis="y", colors="tab:blue")
    contribution_axis.set_ylabel("Sum(beta x daily style return)", color="tab:green")
    contribution_axis.tick_params(axis="y", colors="tab:green")
    ax.grid(axis="y", color="gray", alpha=.2, linewidth=.7)
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = right.get_legend_handles_labels()
    handles3, labels3 = contribution_axis.get_legend_handles_labels()
    ax.legend(handles + handles2 + handles3, labels + labels2 + labels3, loc="best")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from v2.SingleFactorTest.base.create_base import create_base

    base = create_base()
    domain = "index"
    table = domain_table(base, domain=domain)
    print(f"{domain} domain summary:")
    print(table.to_string(float_format=lambda value: f"{value:.4f}"))

    fig = plot_barra_signal_exposure(base)
    print("Signal beta and holding exposure:")
    print(base.barra_section_table.to_string(float_format=lambda value: f"{value:.4f}"))
    fig = plot_barra_return_beta(base)
    print("Regression beta, cumulative Barra return, and contribution:")
    print(base.barra_return_table.to_string(float_format=lambda value: f"{value:.6f}"))
    plt.show()
