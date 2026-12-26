"""最终 Alpha 的统一 1 日 VWAP 回测；修改顶部配置后直接运行。"""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import ROOT, Config
from data.prepare import load_dates, load_ticks
from CalcAlpha.baseline.data_utils import DATA_ROOT, load_binary
from CalcAlpha.baseline.test_composites import table_monthly_ic
from GetData.data_pool import DataPool
import SingleFactorTest.base.maths as m

# 数据与回测设置：fixed 或 rolling；默认所有已完成预测的模型。
MODE = Config().split.mode
MODELS_DIR = Config().output / MODE / Config().label_variant
OUTPUT = Config().output / f'backtest_{MODE}_1d' / Config().label_variant
START, END = None, None  # 信号日期，None 表示全部共同样本外日期
GROUPS = 10


def load_axis(folder, dates_file, ticks_file):
    """仅保留六位股票代码；股票索引映射回原始矩阵。"""
    dates = pd.DatetimeIndex(load_dates(folder/dates_file))
    ticks, ids = load_ticks(folder/ticks_file)
    return dates, ticks, ids, pd.Index(ticks[ids])


def load_data(root, models_dir, start=None, end=None):
    """对齐预测与 VWAP 收益，各模型独立按单因子口径处理 Alpha。"""
    dates, ticks, ids, codes = load_axis(root, 'factor_trade_dates.npy', 'stock_tick.npy')
    path = root/'vwap_ret.bin'
    shape = (len(dates), len(ticks))
    raw = load_binary(path, shape)
    dates = dates.dropna()  # 原始收益仍按完整轴 mmap；只去除尾部空位。
    common_dates, common_codes = dates, codes
    sources = {}
    for p in sorted(models_dir.iterdir()):
        if not (p/'alpha.npy').is_file():
            continue
        d, s, ix, c = load_axis(p, 'alpha_dates.npy', 'alpha_ticks.npy')
        a = np.load(p/'alpha.npy', mmap_mode='r')
        if a.shape != (len(d), len(s)):
            raise ValueError(f'Alpha 文件与自身索引不匹配: {p}')
        d = d.dropna()
        if not d.isin(dates).all() or not c.isin(codes).all():
            raise ValueError(f'Alpha 与原始收益索引不匹配: {p}')
        sources[p.name] = (a, d, ix, c)
        common_dates = common_dates.intersection(d)
        common_codes = common_codes.intersection(c)
    if start is not None:
        common_dates = common_dates[common_dates >= pd.Timestamp(start)]
    if end is not None:
        common_dates = common_dates[common_dates <= pd.Timestamp(end)]
    days = dates.get_indexer(common_dates)
    # 信号日 t 买入在 t+1、卖出在 t+2；末尾无完整收益的信号不回测。
    days = days[days + 2 < len(dates)]
    if not sources or not len(days) or not len(common_codes) or np.any(np.diff(days) != 1):
        raise ValueError('没有共同连续的有效回测区间或股票池')
    common_dates = dates[days]
    cols = ids[codes.get_indexer(common_codes)]
    alphas = {name: np.asarray(a[np.ix_(d.get_indexer(common_dates), ix[c.get_indexer(common_codes)])], dtype=np.float32)
              for name, (a, d, ix, c) in sources.items()}
    with DataPool(DATA_ROOT, asset='stock') as pool:
        def field(path):
            return pool.get_field(path).reindex(index=common_dates, columns=common_codes).to_numpy()
        valid = (field('basic/tradable_t') == 1) & ~pd.isna(field('d_essentials/pct'))
        industry, cap = field('industry/industry'), field('d_essentials/circ_mv')
        for name, a in alphas.items():
            a = m.transform(np.where(valid & np.isfinite(a), a, np.nan), 'asinh')
            alphas[name] = m.standardize(m.neutralize(a, industry, cap))
    # 原始 ret[t] = VWAP[t+1]/VWAP[t]-1，不使用标准化后的训练标签。
    y = np.asarray(raw[np.ix_(days+1, cols)], dtype=np.float64)
    return common_dates.rename('signal_date'), alphas, y


def correlations(a, y):
    valid = np.isfinite(a) & np.isfinite(y)
    x, r = a[valid], y[valid]
    if len(x) < 3 or x.std() == 0 or r.std() == 0:
        return np.nan, np.nan, len(x)
    return np.corrcoef(x, r)[0, 1], np.corrcoef(pd.Series(x).rank(), pd.Series(r).rank())[0, 1], len(x)


def weights(a, groups):
    """与 FactorBase 相同的平均排名分组，组内等权，多头减空头。"""
    scores = pd.Series(a)
    codes = np.ceil((scores.rank()-0.5)/scores.count()*groups).clip(1, groups)
    if scores.nunique() <= 1:
        codes[:] = np.nan
    w = np.zeros((groups+1, len(a)), dtype=np.float64)
    for i in range(groups):
        ids = np.flatnonzero(codes.to_numpy() == i+1)
        if len(ids):
            w[i, ids] = 1/len(ids)
    w[-1] = w[-2]-w[0]
    return w


def backtest(alpha, y, dates, groups):
    """组收益跳过缺失标签，换手按相邻目标持仓计算，与 basic_info 一致。"""
    daily, returns, turns, missing = [], [], [], []
    previous = None
    for a, r in zip(alpha, y):
        daily.append((*correlations(a, r), int(np.isfinite(a).sum())))
        w = weights(a, groups)
        bad = ~np.isfinite(r)
        group_ret = np.array([pd.Series(r[leg > 0]).mean() for leg in w[:-1]])
        pnl = np.r_[group_ret, group_ret[-1]-group_ret[0]]
        if (1+pnl <= 0).any():
            raise ValueError('组合净资产非正')
        if previous is None:
            previous = np.zeros_like(w)
        denominator = np.abs(previous).sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            turns.append(.5*np.abs(w-previous).sum(axis=1)/denominator)
        previous = w
        returns.append(pnl)
        missing.append(np.abs(w) @ bad.astype(float))
    names = [f'G{i+1}' for i in range(groups)]+['LongShort']
    ic = pd.DataFrame(daily, index=dates, columns=['ic', 'rankic', 'n_label', 'n_signal'])
    return ic, *(pd.DataFrame(x, index=dates, columns=names) for x in (returns, turns, missing))


def performance(returns, turnover):
    """复利年化、算术均值夏普（无风险利率为0）、单边换手。"""
    result = pd.DataFrame({name: m.performance(returns[name], turnover[name])
                           for name in returns}).T
    result = result.rename(columns={'annual_vol': 'annual_volatility', 'turnover': 'turnover_daily'})
    result['cumulative_return'] = (1+returns).prod(min_count=1)-1
    return result


def plot(frame, path, title):
    initial = pd.DataFrame(0., index=[frame.index[0]-pd.Timedelta(days=1)], columns=frame.columns)
    ax = pd.concat([initial, frame]).plot(figsize=(11, 6), title=title)
    ax.set_ylabel('Cumulative return')
    ax.grid(alpha=.2)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)


def run(root=ROOT, models_dir=MODELS_DIR, output=OUTPUT, start=START, end=END, groups=GROUPS):
    root, models_dir, output = map(Path, (root, models_dir, output))
    dates, alphas, y = load_data(root, models_dir, start, end)
    output.mkdir(parents=True, exist_ok=True)
    summaries, perfs, navs = [], [], {}
    for model, alpha in alphas.items():
        p = output/model
        p.mkdir(exist_ok=True)
        daily, returns, turnover, missing = backtest(alpha, y, dates, groups)
        nav = (1+returns).cumprod()
        perf = performance(returns, turnover)
        perf['missing_return_weight_mean'] = missing.mean()
        perf.index.name = 'portfolio'
        perfs.append(perf.reset_index().assign(model=model))
        stats = daily[['ic', 'rankic']]
        for metric in ('ic', 'rankic'):
            table_monthly_ic(stats[metric], dates[0]).to_csv(p/f'monthly_{metric}.csv')
        yearly = []
        for year, r in returns.groupby(returns.index.year):
            row = performance(r, turnover.loc[r.index])
            s = stats.loc[r.index]
            mean_y, std_y = s.mean(), s.std().replace(0, np.nan)
            row = row.assign(year=year, IC=mean_y.ic, RankIC=mean_y.rankic,
                             ICIR=mean_y.ic/std_y.ic, RankICIR=mean_y.rankic/std_y.rankic,
                             backtest_days=len(r))
            yearly.append(row.rename_axis('portfolio').reset_index())
        yearly = pd.concat(yearly, ignore_index=True)
        yearly.to_csv(p/'yearly.csv', index=False)
        print(f'\n{model}: yearly performance')
        print(yearly[yearly.portfolio.isin(['LongShort', f'G{groups}'])].to_string(index=False))
        mean, std = stats.mean(), stats.std().replace(0, np.nan)
        summaries.append(dict(model=model, IC=mean.ic, RankIC=mean.rankic, ICIR=mean.ic/std.ic,
                              RankICIR=mean.rankic/std.rankic, evaluated_days=int(daily.rankic.notna().sum()),
                              backtest_days=len(dates)))
        for name, frame in [('daily_ic', daily), ('daily_returns', returns), ('daily_turnover', turnover),
                            ('missing_return_weight', missing), ('nav', nav), ('performance', perf)]:
            frame.to_csv(p/f'{name}.csv')
        plot(nav.iloc[:, :groups]-1, p/'group_returns.png', f'{model}: 1-day VWAP')
        navs[model] = nav
    ic, perf = pd.DataFrame(summaries), pd.concat(perfs, ignore_index=True)
    ic.to_csv(output/'ic_summary.csv', index=False)
    perf.to_csv(output/'performance.csv', index=False)
    for portfolio, name in [('LongShort', 'longshort_comparison'), (f'G{groups}', 'longonly_comparison')]:
        curves = pd.DataFrame({m: nav[portfolio]-1 for m, nav in navs.items()})
        curves.to_csv(output/f'{name}.csv')
        plot(curves, output/f'{name}.png', f'{portfolio}: 1-day VWAP')
    print(ic.to_string(index=False))
    print(perf[perf.portfolio.isin(['LongShort', f'G{groups}'])].to_string(index=False))
    return ic, perf


if __name__ == '__main__':
    run()
