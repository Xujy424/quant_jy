"""比较模型的月均 IC、RankIC，以及多头超额和多空复利收益。

信号 t 对应 vwap_ret.shift(-1)[t]；最高/最低组各配置 100% 仓位，
组内按预测绝对值加权，多空总敞口为 200%，不计交易成本及融券限制。
市场基准按流通市值加权，独立于模型覆盖；超额先每日相减再复利。
月度 IC/RankIC 为每日截面 Pearson/Spearman 相关系数的月内均值。
只保存 cumulative_ret.png 和 ic.png；运行参数在文件底部配置。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(PROJECT))

from CalcAlpha.baseline.data_utils import DATA_ROOT
from CalcAlpha.Models.expanse.style_rotation import load_returns, read_field
from GetData import DataPool
from SingleFactorTest.base.factorbase import FactorBase


def weighted_return(weights, future):
    """计算持仓收益；任一持仓缺少收益时整日无效，不重新分配权重。"""
    held = weights.gt(0)
    complete = (~held | np.isfinite(future)).all(axis=1)
    return (weights * future).sum(axis=1, min_count=1).where(
        complete & weights.sum(axis=1).gt(0))


def portfolio_returns(alpha, future, num_groups):
    """按预测分组，计算多头及多空日收益；选股不使用未来收益。"""
    count = alpha.count(axis=1)
    # 并列预测按股票轴顺序确定分组，保持结果可复现。
    group = np.floor(alpha.rank(axis=1, method="first").sub(1).mul(
        num_groups).div(count.replace(0, np.nan), axis=0)) + 1
    legs = {}
    for name, number in (("long", num_groups), ("short", 1)):
        raw = alpha.abs().where(group.eq(number), 0).fillna(0)
        weights = raw.div(raw.sum(axis=1).replace(0, np.nan), axis=0)
        legs[name] = weighted_return(weights, future).where(count.ge(num_groups))
    return pd.DataFrame({"long": legs["long"],
                         "long_short": legs["long"] - legs["short"]})


def daily_correlations(alpha, future):
    """在相同有效股票上计算每日 IC 和 RankIC，至少需要三只股票。"""
    paired = alpha.notna() & np.isfinite(future)
    x, y = alpha.where(paired), future.where(paired)
    enough = paired.sum(axis=1).ge(3)
    ic = x.corrwith(y, axis=1).where(enough)
    rankic = x.rank(axis=1).corrwith(y.rank(axis=1), axis=1).where(enough)
    return ic, rankic


def process_prediction(prediction, fields, neutralize, transform):
    """可选地复用因子预处理；默认直接使用原始预测。"""
    if not neutralize and transform is None:
        return prediction
    base = FactorBase("prediction", neutralize=neutralize, transform=transform)
    base.dates, base.ticks = prediction.index, prediction.columns
    base.raw_alpha, base.pct, base.fields = prediction, fields["pct"] * .01, fields
    return base.process_alpha()


def market_return(fields, future, valid):
    """按流通市值加权构建市场基准，仅纳入可交易且收益已知的股票。"""
    cap = fields["market_cap"]
    cap = cap.where(valid & np.isfinite(future) & np.isfinite(cap) & cap.gt(0), 0)
    weights = cap.div(cap.sum(axis=1).replace(0, np.nan), axis=0)
    return weighted_return(weights, future)


def plot_returns(returns, benchmark, output):
    """绘制多头超额与多空复利曲线，所有曲线使用共同有效日期。"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    excess = pd.DataFrame({k: v["long"] for k, v in returns.items()}).sub(benchmark, axis=0)
    long_short = pd.DataFrame({k: v["long_short"] for k, v in returns.items()})
    common = excess.notna().all(axis=1) & long_short.notna().all(axis=1)
    if not common.any():
        raise ValueError("No common valid portfolio/benchmark dates")
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), constrained_layout=True)
    for ax, daily, title in zip(axes, (excess, long_short),
                               ("Long excess over market", "Long - short (gross exposure 2)")):
        ((1 + daily.loc[common]).cumprod() - 1).plot(ax=ax, linewidth=1.1)
        ax.set_title(title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.axhline(0, color="grey", linewidth=.5)
        ax.grid(alpha=.2)
    fig.suptitle("Compounded next-day VWAP returns; no transaction costs")
    fig.savefig(output / "model_cumulative_ret.png", dpi=160)
    plt.close(fig)


def monthly_correlations(ics, rankics):
    """统一各模型和指标的有效日期，再按月计算每日相关系数的均值。"""
    common = ics.notna().all(axis=1) & rankics.notna().all(axis=1)
    if not common.any():
        raise ValueError("No common valid IC/RankIC dates")
    # 保留期间内的空月份，避免将缺失月份误画为零。
    months = pd.period_range(ics.index.min(), ics.index.max(), freq="M")
    return tuple(daily.loc[common].groupby(daily.index[common].to_period("M"))
                 .mean().reindex(months) for daily in (ics, rankics))


def plot_ic(monthly_ic, monthly_rankic, output):
    """绘制月均 IC/RankIC 热力图，共用零中心色阶；缺失值显示灰色。"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    values = np.concatenate([monthly_ic.to_numpy().ravel(), monthly_rankic.to_numpy().ravel()])
    finite = values[np.isfinite(values)]
    limit = max(float(np.abs(finite).max()), 1e-8) if finite.size else 1e-8
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    # 每个月留出足够空间，避免四年数据的数值标注挤在一起。
    fig, axes = plt.subplots(2, 1, figsize=(max(14, len(monthly_ic) * .65),
                                          max(6, len(monthly_ic.columns) * 1.1 + 2)),
                             constrained_layout=True)
    for ax, monthly, label in zip(axes, (monthly_ic, monthly_rankic), ("IC", "RankIC")):
        values = monthly.to_numpy().T
        im = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap="RdBu_r", norm=norm)
        ax.set_facecolor("#eeeeee")
        ax.set_xticks(range(len(monthly)), monthly.index.astype(str), rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(monthly.columns)), monthly.columns)
        ax.set_title(f"Monthly mean daily {label} vs next-day VWAP returns")
        # 深色格使用白字，确保正负极值处的数值仍然清晰。
        for row, col in zip(*np.where(np.isfinite(values))):
            value = values[row, col]
            ax.text(col, row, f"{value:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(value) > limit * .65 else "black")
    fig.colorbar(im, ax=axes.tolist(), fraction=.02, pad=.01, label="Monthly mean correlation")
    fig.suptitle("Monthly IC / RankIC; grey = no valid observations")
    fig.savefig(output / "model_ic.png", dpi=160)
    plt.close(fig)


def run(names, source, data_root, output, start=None, end=None,
        num_groups=10, include_mean=True, neutralize=False, transform=None):
    """加载公共数据一次，逐模型计算，最后只输出两张图片。"""
    names = dict(names)
    if not names or num_groups < 2:
        raise ValueError("Provide models and num_groups >= 2")
    if include_mean and "model_mean" in names:
        raise ValueError("model_mean is reserved for the computed prediction mean")
    vwap = load_returns(Path(source))
    start = pd.Timestamp(start) if start else vwap.index.min()
    end = pd.Timestamp(end) if end else vwap.index.max()
    if start > end:
        raise ValueError("start must be <= end")
    with DataPool(data_root, asset="stock") as data:
        calendar = pd.DatetimeIndex(data.axis.trade_dates)
        dates = calendar[(calendar >= start) & (calendar <= end)]
        if dates.empty:
            raise ValueError("No trading dates in interval")
        ticks = pd.Index(data.axis.ticks).astype(str)
        # 先在完整交易日轴上平移收益，再截取区间，防止边界错位。
        future = vwap.shift(-1).reindex(index=dates, columns=ticks)
        fields = {key: read_field(data, path, dates, ticks) for key, path in {
            "tradable_t": "basic/tradable_t", "market_cap": "d_essentials/circ_mv",
            "pct": "d_essentials/pct"}.items()}
        valid = fields["tradable_t"].eq(1) & np.isfinite(fields["pct"])
        benchmark = market_return(fields, future, valid)
        if neutralize:
            fields["industry"] = read_field(data, "industry/industry", dates, ticks)
        returns, ics, rankics = {}, {}, {}
        # 仅在需要模型均值时分配累加矩阵，逐模型读取以节省内存。
        if include_mean:
            total = pd.DataFrame(0., index=dates, columns=ticks)
            counts = pd.DataFrame(0, index=dates, columns=ticks)

        for name, field in names.items():
            print(f"Processing {name}: {field}", flush=True)
            prediction = read_field(data, f"factor_pool/{field}", dates, ticks)
            prediction = prediction.where(np.isfinite(prediction))
            if include_mean:
                total += prediction.fillna(0)
                counts += prediction.notna()
            prediction = process_prediction(prediction, fields, neutralize, transform)
            alpha = prediction.where(valid & np.isfinite(prediction))
            returns[name] = portfolio_returns(alpha, future, num_groups)
            ics[name], rankics[name] = daily_correlations(alpha, future)
        if include_mean:
            # 原始预测先取均值，再按与单模型相同的规则预处理。
            prediction = total.div(counts.replace(0, np.nan))
            prediction = process_prediction(prediction, fields, neutralize, transform)
            alpha = prediction.where(valid & np.isfinite(prediction))
            returns["model_mean"] = portfolio_returns(alpha, future, num_groups)
            ics["model_mean"], rankics["model_mean"] = daily_correlations(alpha, future)
    ics, rankics = pd.DataFrame(ics), pd.DataFrame(rankics)
    monthly_ic, monthly_rankic = monthly_correlations(ics, rankics)
    import matplotlib
    matplotlib.use("Agg")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plot_returns(returns, benchmark, output)
    plot_ic(monthly_ic, monthly_rankic, output)
    print(f"Saved cumulative_ret.png and ic.png to {output.resolve()}", flush=True)
    return returns, rankics, benchmark


if __name__ == "__main__":
    run(
        names={
            "equal": "sjk_equal",
            "icir": "sjk_icir",
            "elastic_net": "sjk_elastic_net",
            "lightgbm": "sjk_lightgbm",
            "mlp": "sjk_mlp_rolling_zscore_1d",
            "gru_base": "sjk_gru_base_rolling_zscore_1d",
            "cross_transformer": "sjk_cross_transformer_rolling_zscore_1d",
            "transformer_gat": "sjk_base_rolling_zscore_1d",
            # "moe": "sjk_moe_rolling_zscore_1d",
            # "film": "sjk_film_rolling_zscore_1d",
            # "concat": "sjk_concat_rolling_zscore_1d",
            # "base": "sjk_base_rolling_zscore_1d",
        },
        source=DATA_ROOT / "stock/model_input/sjk",
        data_root=DATA_ROOT,
        output=PROJECT / "outputs/cumulative_ret_ic",
        start="2021-01-01", end="2024-12-31",
        num_groups=10, include_mean=True,
        neutralize=False, transform=None,
    )
