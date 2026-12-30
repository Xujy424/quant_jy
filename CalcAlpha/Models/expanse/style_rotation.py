"""风格轮动观察：一张公共风格收益图，每个模型一张暴露与相关性图。

过去 62 个交易日回归，每隔 62 个交易日展示一次完整窗口。
上图为同窗口风格因子日收益的加总，下图为多空日收益对风格日收益的
含截距多元 OLS 系数。暴露是窗口内的统计估计，不是事前持仓暴露。
全部序列按信号日对齐，不计交易成本；参数在文件底部配置。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(PROJECT))

from CalcAlpha.baseline.data_utils import DATA_ROOT, load_binary
from GetData import DataPool
from SingleFactorTest.base.factorbase import BARRA_FIELDS, FactorBase


def load_returns(source):
    """加载完整交易日轴上的 VWAP 收益，确保平移时不发生日期错位。"""
    dates = pd.DatetimeIndex(pd.to_datetime(np.load(source / "factor_trade_dates.npy", allow_pickle=True)))
    ticks = np.char.strip(np.load(source / "stock_tick.npy", allow_pickle=True).astype(str))
    values = load_binary(source / "vwap_ret.bin", (len(dates), len(ticks)))
    valid_ticks = ~np.isin(ticks, ["", "0", "000000", "nan", "None"])
    frame = pd.DataFrame(values[np.ix_(~dates.isna(), valid_ticks)],
                         index=dates[~dates.isna()], columns=ticks[valid_ticks])
    if frame.index.has_duplicates or frame.columns.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError('VWAP dates must increase; date and stock axes must be unique.')
    return frame.where(np.isfinite(frame))


def read_field(data, field, dates, ticks):
    """读取字段并对齐公共交易日和股票轴。"""
    values = data.read(field, dates[-1], dates[0], copy=False)
    return pd.DataFrame(values, index=dates, columns=ticks)


def prediction_weights(prediction, fields, groups, neutralize, transform):
    """复用 FactorBase 预处理、分组及因子值加权持仓构建。"""
    base = FactorBase("style_rotation", neutralize=neutralize, transform=transform,
                      normalization="factor", num_groups=groups)
    base.dates, base.ticks = prediction.index, prediction.columns
    base.raw_alpha, base.pct = prediction, fields["pct"] * .01
    base.fields = {"tradable_t": fields["tradable"], "industry": fields["industry"],
                   "market_cap": fields["market_cap"]}
    base.domain_masks = {"universe": fields["tradable"].eq(1)}
    universe = base.domain_masks["universe"].astype(float)
    base.domain_weights = {"universe": universe.div(
        universe.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)}
    base.process_alpha()
    targets = base.cal_target_holding(
        strategy="absolute", construction="longshort", normalization="factor",
        num_groups=groups, group_numbers=(groups, 1))
    valid = base.long_target.sum(axis=1).gt(0) & base.short_target.abs().sum(axis=1).gt(0)
    # 框架返回执行日持仓，还原为信号日以匹配已经平移的未来收益。
    return targets.shift(-1).where(valid, axis=0)


def fit_style_returns(returns, styles, fields):
    """复用含行业控制的截面 WLS，输出与信号日对齐的风格因子收益。"""
    base = FactorBase("style_rotation")
    base.dates, base.pct = returns.index, returns
    base.fields = {"barra": styles, "industry": fields["industry"], "market_cap": fields["market_cap"]}
    return base.cal_barra_ret().shift(-1)


def portfolio_return(weights, future):
    """保留原始多空权重；任一持仓缺少收益时整日无效，不重新配权。"""
    held = weights.ne(0) & weights.notna()
    valid = (np.isfinite(weights).all(axis=1) & weights.abs().sum(axis=1).gt(0)
             & (~held | np.isfinite(future)).all(axis=1))
    return (weights * future).sum(axis=1, min_count=1).where(valid)


def regression_beta(factors, returns):
    """一次求解所有模型的含截距 OLS；缺失、常量或共线时返回空值。"""
    beta = np.full((factors.shape[1], returns.shape[1]), np.nan)
    if not np.isfinite(factors).all() or not np.isfinite(returns).all():
        return beta
    scale = factors.std(axis=0)
    if (scale == 0).any():
        return beta
    # 标准化仅改善数值条件，最终除以标准差还原原始单位的回归系数。
    x = np.column_stack([np.ones(len(factors)), (factors - factors.mean(axis=0)) / scale])
    coefficients, _, rank, _ = np.linalg.lstsq(x, returns, rcond=None)
    if rank == x.shape[1]:
        beta[:] = coefficients[1:] / scale[:, None]
    return beta


def rolling_exposures(portfolios, factors, window=62):
    """计算尾随窗口 OLS 暴露，按固定交易日步长采样，并汇总同窗口风格收益。"""
    if len(factors) < window:
        raise ValueError("Not enough trading dates for a full regression window")
    # 不先删除缺失日期，保证窗口始终是 62 个交易日，而非 62 个有效观测。
    ends = np.arange(window - 1, len(factors), window)
    labels = [f"{factors.index[end-window+1]:%Y-%m-%d}\n{factors.index[end]:%Y-%m-%d}"
              for end in ends]
    # 仅转换一次数组；窗口内不反复对齐 DataFrame，也不逐模型重复求解。
    f_values = factors.to_numpy(dtype=float)
    y_values = portfolios.reindex(factors.index).to_numpy(dtype=float)
    sums = np.full((len(ends), factors.shape[1]), np.nan)
    betas = np.full((len(ends), factors.shape[1], portfolios.shape[1]), np.nan)
    counts = np.zeros(len(ends), dtype=int)
    for i, end in enumerate(ends):
        f = f_values[end-window+1:end+1]
        y = y_values[end-window+1:end+1]
        # 各模型共用样本，上方风格收益也使用同一完整窗口；缺失则整列留空。
        beta = regression_beta(f, y)
        if not np.isfinite(beta).all():
            continue
        sums[i], betas[i], counts[i] = f.sum(axis=0), beta, window
    style_returns = pd.DataFrame(sums, index=labels, columns=factors.columns)
    exposures = {name: pd.DataFrame(betas[:, :, i], index=labels, columns=factors.columns)
                 for i, name in enumerate(portfolios)}
    observations = pd.Series(counts, index=labels, name="observations")
    return style_returns, exposures, observations



def color_limit(frames):
    """计算以零为中心的统一色阶，兼容全部缺失或全部为零。"""
    values = np.concatenate([frame.to_numpy().ravel() for frame in frames])
    finite = values[np.isfinite(values)]
    return max(float(np.abs(finite).max()), 1e-8) if finite.size else 1e-8


def cross_sectional_correlations(style_returns, exposures, lag=0):
    """逐窗口计算 exposure_t 与 return_(t-lag) 的风格截面 Pearson 相关。

    至少需要三个有效风格，常量截面相关性无定义；该指标描述同期匹配，
    不能直接解释为对未来风格收益的预测能力。
    """
    if lag not in (0, 1, 2):
        raise ValueError("lag must be 0, 1 or 2")
    # 在完整展示窗口轴上平移，不跳过缺失窗口；最早 lag 期自然留空。
    previous_returns = style_returns.shift(lag)
    correlations = {}
    for name, exposure in exposures.items():
        x = exposure.reindex(index=style_returns.index, columns=style_returns.columns)
        paired = np.isfinite(x) & np.isfinite(previous_returns)
        x, y = x.where(paired), previous_returns.where(paired)
        valid = paired.sum(axis=1).ge(3) & x.std(axis=1).gt(0) & y.std(axis=1).gt(0)
        correlations[name] = x.corrwith(y, axis=1).where(valid)
    return pd.DataFrame(correlations, index=style_returns.index)


def plot_correlations(ax, correlations, labels, window):
    """绘制风格截面相关曲线，位置与上方热力图的窗口逐列对齐。"""
    positions = np.arange(len(labels))
    # 三种颜色区分收益滞后期数；每张图仅绘制一个模型。
    for lag, frame in correlations.items():
        for name in frame:
            ax.plot(positions, frame[name], color=f"C{lag}",
                    linestyle=("-", "--", ":")[lag], marker="o", markersize=3,
                    linewidth=1.2, label="return t" + (f"-{lag}" if lag else ""))
    ax.axhline(0, color="grey", linewidth=.7)
    ax.set_ylim(-1.05, 1.05)
    if len(labels):
        ax.set_xlim(-.5, len(labels) - .5)
    ax.set_xticks(positions, labels, rotation=45, ha="right", fontsize=8)
    ax.set_title(f"Exposure t vs returns t / t-1 / t-2 ({window}D)")
    ax.set_ylabel("Cross-sectional Pearson r")
    ax.grid(axis="y", alpha=.2)
    ax.legend(ncol=3, fontsize=8)


def draw_heatmap(fig, ax, frame, labels, title, bound, unit):
    """绘制单幅热力图及颜色条，不负责保存文件。"""
    from matplotlib.colors import TwoSlopeNorm

    ax.set_title(title)
    if frame.empty:
        ax.text(.5, .5, "No valid windows", transform=ax.transAxes, ha="center")
        ax.set_axis_off()
        return None
    values = frame.to_numpy().T
    im = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap="RdBu_r",
                   norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound))
    ax.set_facecolor("#eeeeee")
    ax.set_yticks(range(len(frame.columns)), frame.columns)
    ax.set_xticks(range(len(frame)), labels, rotation=45, ha="right", fontsize=8)
    for row, col in zip(*np.where(np.isfinite(values))):
        value = values[row, col]
        ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(value) > .65 * bound else "black")
    fig.colorbar(im, ax=ax, fraction=.02, pad=.01, label=unit)
    return im


def plot_heatmap(style_returns, exposures, output, window):
    """公共收益只画一次；逐模型输出暴露热力图与三期相关曲线。"""
    import re
    import matplotlib.pyplot as plt

    output = Path(output)
    valid = style_returns.notna().any(axis=1)
    returns = style_returns.loc[valid] * 100
    labels = [str(label).split("\n")[-1][:7] for label in returns.index]
    width = max(10, len(labels) * .7)
    fig, ax = plt.subplots(figsize=(width, 3.8), constrained_layout=True)
    draw_heatmap(fig, ax, returns, labels, f"Style returns ({window}D, %)",
                 color_limit([returns]), "Return (%)")
    fig.savefig(output / "style_returns.png", dpi=160)
    plt.close(fig)

    # 各模型暴露共用色阶，方便跨模型比较；滞后计算保留完整窗口轴。
    bound = color_limit(list(exposures.values()))
    for i, (name, exposure) in enumerate(exposures.items()):
        fig, axes = plt.subplots(2, 1, figsize=(width, 7.6), constrained_layout=True)
        im = draw_heatmap(fig, axes[0], exposure.reindex(returns.index), labels,
                          f"{name}: exposure ({window}D)", bound, "Beta")
        correlations = {lag: cross_sectional_correlations(style_returns, {name: exposure}, lag)
                            .reindex(returns.index) for lag in (0, 1, 2)}
        plot_correlations(axes[1], correlations, labels, window)
        if im is not None:
            spacer = fig.colorbar(im, ax=axes[1], fraction=.02, pad=.01)
            spacer.ax.set_visible(False)
        filename = re.sub(r"[^\w.-]+", "_", str(name)).strip(".") or "model"
        fig.savefig(output / f"{i+1:02d}_{filename}_exposure.png", dpi=160)
        plt.close(fig)


def load_market_data(data, vwap, start, end):
    """读取公共字段并估计风格收益，返回信号日收益和回测日期。"""
    calendar = pd.DatetimeIndex(data.axis.trade_dates)
    # 多读下一日，供截面风格收益估计使用；持仓直接使用信号日，无须平移。
    first = calendar.searchsorted(start)
    stop = min(len(calendar), calendar.searchsorted(end, side="right") + 1)
    dates = calendar[first:stop]
    required = calendar[(calendar >= start) & (calendar <= end)]
    if required.empty or not required.isin(vwap.index).all():
        raise ValueError("No requested dates or VWAP dates are missing")
    ticks = pd.Index(data.axis.ticks).astype(str)
    fields = {name: read_field(data, path, dates, ticks) for name, path in {
        "tradable": "basic/tradable_t", "pct": "d_essentials/pct",
        "industry": "industry/industry", "market_cap": "d_essentials/circ_mv"}.items()}
    styles = {name: read_field(data, path, dates, ticks) for name, path in BARRA_FIELDS.items()}
    fields["future"] = vwap.shift(-1).reindex(index=dates, columns=ticks)
    factors = fit_style_returns(vwap.reindex(index=dates, columns=ticks), styles, fields)
    return fields, factors, required


def run(names, source, data_root, output, start, end, num_groups=10,
        neutralize=True, transform="asinh", window=62):
    """公共数据只读一次，计算收益后输出公共风格图及各模型诊断图。"""
    if not names or num_groups < 2:
        raise ValueError("Provide models and num_groups >= 2")
    if not isinstance(window, int) or window <= len(BARRA_FIELDS) + 1:
        raise ValueError("window must be an integer exceeding factor count + 1")
    vwap = load_returns(Path(source))
    start = pd.Timestamp(start) if start else vwap.index.min()
    end = pd.Timestamp(end) if end else vwap.index.max()
    if start > end:
        raise ValueError("start must not exceed end")
    portfolios = {}
    with DataPool(data_root, asset="stock") as data:
        fields, factors, required = load_market_data(data, vwap, start, end)
        dates, ticks = fields["future"].index, fields["future"].columns
        for model, field in names.items():
            print(f"Processing {model}: factor_pool/{field}", flush=True)
            prediction = read_field(data, f"factor_pool/{field}", dates, ticks)
            weights = prediction_weights(prediction, fields, num_groups, neutralize, transform)
            portfolios[model] = portfolio_return(weights, fields["future"])
    factors = factors.reindex(required)
    portfolios = pd.DataFrame(portfolios).reindex(required)
    # 单一窗口参数同时决定回归长度、展示间隔及滞后一期的交易日长度。
    style_returns, exposures, observations = rolling_exposures(portfolios, factors, window)
    print(f"Valid windows: {observations.gt(0).sum()}/{len(observations)}", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plot_heatmap(style_returns, exposures, output, window)
    print(f"Saved style_returns.png and {len(exposures)} model figures to {output.resolve()}", flush=True)
    return style_returns, exposures, observations


if __name__ == "__main__":
    # 在此显式设置参数，增加字典条目即可同时分析多个模型。
    run(
        names={
            "moe": "sjk_moe_rolling_zscore_1d",
            "film": "sjk_film_rolling_zscore_1d",
            "concat": "sjk_concat_rolling_zscore_1d",
            "base": "sjk_base_rolling_zscore_1d",
        },
        window=62,  # 回归长度和展示间隔；滞后一期也对应此交易日数
        start="2021-01-01",
        end="2024-12-31",
        num_groups=10,
        neutralize=True,
        transform="asinh",
        data_root=DATA_ROOT,
        source=DATA_ROOT / "stock/model_input/sjk",
        output=PROJECT / "outputs/style_rotation",
    )
