"""Excel 布局对应的控件和原始函数映射。"""


def choice(label, values, default=None):
    return dict(label=label, choices=values, default=values[0] if default is None else default)


def number(label, default, minimum=0, step="any"):
    return dict(label=label, default=default, min=minimum, step=step)


GROUPS = dict(
    construction=choice("组合", ["longshort", "long", "short"]),
    num_groups=choice("分组数", [10, 5, 3, 2]),
    long_group=choice("多头组", list(range(1, 11)), 10),
    short_group=choice("空头组", list(range(1, 11)), 1),
)
DOMAIN = dict(domain=choice("分组域", ["universe", "index", "industry"]),
              name=choice("域名称", ["equal"]))
HORIZON = dict(horizon=choice("收益周期", [1, 3, 5, 10, 20]))
PORTFOLIO = dict(
    strategy=choice("策略", ["enhanced", "absolute", "market_neutral"]),
    **GROUPS, normalization=choice("权重", ["factor", "market_cap", "equal"]), **DOMAIN,
    industry_neutral=choice("行业中性", [True, False]),
    active_gross=number("主动敞口", 1.0),
    hedge_method=choice("对冲方式", ["dollar", "beta"]),
    hedge_window=number("对冲窗口", 60, 1, 1),
    hedge_min_periods=number("最少样本", 40, 1, 1),
    commission=number("佣金率", .003), stamp_tax=number("印花税率", .0005),
    max_participation=number("最大参与率", .1),
    impact_coefficient=number("冲击系数", .001), borrow_rate=number("借券年费率", 0),
    execution_price=choice("成交价", ["vwap", "open", "close"]),
    capital=number("资金", 1e8, 1), lot_size=number("整手股数", 100, 1, 1),
    rebalance_days=number("调仓间隔", 1, 1, 1),
)


def card(id, title, module, function, controls=None, wide=False, group=None):
    return dict(id=id, title=title, module=module, function=function,
                controls=controls or {}, wide=wide, group=group)


SECTIONS = [
    dict(title="模块一：因子表现", cards=[
        card("basic", "因子表现图", "overall_cross_section", "plot_basic_info", {**GROUPS, **DOMAIN}, group="cross"),
        card("yearly", "年化表现", "overall_cross_section", "table_yearly_performance", group="cross"),
        card("monthly", "月度表现", "overall_cross_section", "table_monthly_return", wide=True, group="cross"),
    ]),
    dict(title="模块二：因子值分布", cards=[
        card("values_table", "因子分布统计表", "distribution", "value_table", dict(processed=choice("处理后", [True, False]))),
        card("values", "因子值分布图", "distribution", "plot_values", dict(processed=choice("处理后", [True, False]), period=choice("年份", ["Overall"]))),
        card("group_table", "分组收益表", "distribution", "group_table", {**HORIZON, **DOMAIN, "num_groups": GROUPS["num_groups"]}),
        card("groups", "分组收益图", "distribution", "plot_groups", {**HORIZON, **DOMAIN, "num_groups": GROUPS["num_groups"]}),
    ]),
    dict(title="模块三：IC 检验", cards=[
        card("ic_table", "IC 统计表", "ic_test", "ic_stats_table", HORIZON),
        card("ic_distribution", "IC 分布图", "ic_test", "plot_distribution", HORIZON),
        card("ic_decay", "IC 衰减图", "ic_test", "plot_decay"),
        card("ic_cumulative", "累计 IC 分解图", "ic_test", "plot_ic_cumulative", dict(years=choice("年数", [1, 3, 5], 3), **HORIZON)),
    ]),
    dict(title="模块四：分域表现", cards=[
        card("domains", "分域表现表", "section", "domain_table", {**GROUPS, **HORIZON, "domain": choice("分组域", ["industry", "index"]) }),
        card("barra_signal", "Barra 风格约束与组合风险敞口图", "section", "plot_barra_signal_exposure", GROUPS),
        card("barra_return", "Barra 收益暴露与贡献图", "section", "plot_barra_return_beta", GROUPS),
    ]),
    dict(title="模块五：投资组合表现", cards=[
        card("nav", "NAV", "portfolio_tracking", "plot_nav", PORTFOLIO, True, "portfolio"),
        card("pnl", "累计 PnL / 调仓日换手", "portfolio_tracking", "plot_pnl", wide=True, group="portfolio"),
        card("portfolio_ic", "调仓日 IC", "portfolio_tracking", "plot_ics", wide=True, group="portfolio"),
        card("drawdown", "最大回撤水位图", "portfolio_tracking", "plot_maxdrawdown", wide=True, group="portfolio"),
        card("capacity", "资金容量对比", "portfolio_tracking", "performance_table", wide=True, group="portfolio"),
    ]),
]
CARDS = {c["id"]: c for s in SECTIONS for c in s["cards"]}
