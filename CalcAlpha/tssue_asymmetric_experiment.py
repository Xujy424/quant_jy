"""TSSUE：历史盈利惊喜，联合剥离披露前后动量；收盘后计算。"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history



def latest_events(events, asof):
    """按当日可得信息取最新报告期，披露次日起生效，与 ROE 一致。"""
    return (events.filter(pl.col("publish_date") < pd.Timestamp(asof).date())
            .sort(["tick", "period", "priority", "publish_date", "id"])
            .unique("tick", keep="last", maintain_order=True))


def quarterly_history(events, quarters):
    """逐事件生成披露时可得的单季度利润历史，按从旧到新排列。

    按股票、报告期向后匹配披露日可得的累计利润版本，避免引入后续修订。
    多取一期累计利润，用于差分得到最早一期单季利润。
    """
    if events.is_empty():
        return np.empty((0, quarters))
    # 展开历史季度，并用临时行号恢复原事件顺序。
    requests = (events.select("tick", "period", "publish_date").with_row_index("event")
                .with_columns(pl.int_ranges(pl.col("period") - quarters,
                                            pl.col("period") + 1).alias("lookup"))
                .explode("lookup").drop("period").rename({"lookup": "period"})
                .with_columns(pl.col("period").cast(events.schema["period"])))
    # 输入已按股票、报告期、披露日清洗为唯一有效版本。
    source = events.select("tick", "period", "publish_date", "profit").sort("publish_date")
    # 只匹配不晚于本事件披露日的版本，缺失季度保留为空。
    matched = (requests.sort("publish_date").join_asof(
        source, on="publish_date", by=["tick", "period"],
        strategy="backward", check_sortedness=False)
        .sort(["event", "period"]))
    cumulative = matched["profit"].to_numpy().reshape(-1, quarters + 1)
    periods = matched["period"].to_numpy().reshape(-1, quarters + 1)[:, 1:]
    # 一季度累计值即单季利润，其余季度用相邻累计值差分。
    return np.where(periods % 4 == 0, cumulative[:, 1:],
                    cumulative[:, 1:] - cumulative[:, :-1])

def align(axis, targets, values):
    out = np.full(axis.tick_count, np.nan, dtype=np.float32)
    positions = np.array([axis._tick_positions.get(t, -1) for t in targets["tick"]], dtype=np.intp)
    valid = (positions >= 0) & np.isfinite(values)
    out[positions[valid]] = values[valid]
    return out


@dataclass(frozen=True)
class TSSUEConfig:
    history_quarters: int = 8
    scale_method: str = "ridge"  # std / floor / ridge / add / l4 / mad_ridge / shrink / rms
    scale_floor: float = 0.05

    export_dir: str | None = None
    shrink_weight: float = 0.25
    prior_ratio: float = 0.10

    def __post_init__(self):
        if self.history_quarters < 2:
            raise ValueError("history_quarters must be at least 2")
        if self.scale_method not in {"std", "floor", "ridge", "add", "l4", "mad_ridge", "shrink", "rms"}:
            raise ValueError("unknown scale_method")
        if not np.isfinite(self.scale_floor) or self.scale_floor <= 0:
            raise ValueError("scale_floor must be finite and positive")
        if not 0 < self.shrink_weight < 1 or not np.isfinite(self.prior_ratio) or self.prior_ratio <= 0:
            raise ValueError("invalid shrinkage parameters")


def surprise_components(profit, params):
    """历史盈利尺度只使用当期之前的季度，不含当期惊喜。"""
    profit = np.asarray(profit, dtype=np.float64)
    changes = profit[:, 4:] - profit[:, :-4]
    history = changes[:, :-1]
    if history.shape[1] < 2:
        raise ValueError("at least two historical changes required")
    surprise = changes[:, -1] - history.mean(axis=1)
    sigma = history.std(axis=1, ddof=1)
    # 历史8期同比增量对应的8个单季利润，不包含当期。
    level = np.median(np.abs(profit[:, 4:-1]), axis=1)
    floor = params.scale_floor * level
    if params.scale_method == "std":
        scale = sigma
    elif params.scale_method == "floor":
        scale = np.maximum(sigma, floor)
    elif params.scale_method == "ridge":
        scale = np.hypot(sigma, floor)
    elif params.scale_method == "add":
        scale = sigma + floor
    elif params.scale_method == "l4":
        scale = np.sqrt(np.hypot(sigma * sigma, floor * floor))
    elif params.scale_method == "mad_ridge":
        mad = 1.4826 * np.median(np.abs(history - np.median(history, axis=1, keepdims=True)), axis=1)
        scale = np.hypot(mad, floor)
    elif params.scale_method == "shrink":
        # Fixed relative prior, not estimated from future or same-day peers.
        w = params.shrink_weight
        scale = np.hypot(np.sqrt(1-w)*sigma, np.sqrt(w)*params.prior_ratio*level)
    else:
        # RMS 同时包含历史同比增量的趋势与波动，非纯波动率。
        scale = np.sqrt(np.mean(history ** 2, axis=1))
    valid = (np.isfinite(profit).all(axis=1) & np.isfinite(surprise)
             & np.isfinite(scale) & (scale > 0))
    return surprise, sigma, level, scale, valid


def standardized_surprise(profit, params=None):
    """保持分子不变，仅替换分母；全零历史仍保留 NaN。"""
    if params is None:
        params = TSSUEConfig(scale_method="std")
    surprise, _, _, scale, valid = surprise_components(profit, params)
    out = np.full(len(profit), np.nan)
    out[valid] = surprise[valid] / scale[valid]
    out[~np.isfinite(out)] = np.nan
    return out


class TSSUEFactor(FactorBase):
    name = "tssue"

    def __init__(self, params, *, localdata, connection):
        # 独立输出名称，避免不同分母版本互相覆盖。
        if params.scale_method != "std":
            suffix = (f"_{params.scale_floor:g}".replace(".", "p")
                      if params.scale_method in {"floor", "ridge", "add", "l4", "mad_ridge"} else "")
            if params.scale_method == "shrink":
                suffix = f"_{params.shrink_weight:g}_{params.prior_ratio:g}".replace(".", "p")
            self.name = f"tssue_{params.scale_method}{suffix}"
        super().__init__(params, localdata=localdata, connection=connection)
        self._events = {}
        self._benchmark_year = None

    def fetch(self, asof, params):
        year = pd.Timestamp(asof).year
        key = (year, params)
        if key in self._events:
            return latest_events(self._events[key], asof)
        # 按自然年批量取数并缓存；各事件仍以自身披露日为截止日。
        cutoff = pd.Timestamp(year + 1, 1, 1).date()
        start = pd.Timestamp(year - 6, 1, 1).date()
        # 合并普通财报、科创板财报、快报与预告，优先级为 2、2、1、0。
        # 财报限定合并、调整及完整标志；证券限定股票及市场代码 83、90。
        # 预告取归母净利润预测上下限均值；报告期回溯六年，披露早于下一年。
        sql = f"""
            SELECT f.ID id, s.SecuCode tick, f.EndDate end_date,
                   f.InfoPublDate publish_date, f.NPParentCompanyOwners profit, 2 priority
            FROM dbo.LC_IncomeStatementAll f
            JOIN dbo.SecuMain s ON f.CompanyCode=s.CompanyCode
            WHERE f.EndDate>='{start}' AND f.InfoPublDate<'{cutoff}'
              AND f.IfMerged=1 AND f.IfAdjusted=2 AND f.IfComplete=1
              AND f.BulletinType IN (20,30)
              AND s.SecuCategory=1 AND s.SecuMarket IN (83,90)
            UNION ALL
            SELECT f.ID, s.SecuCode, f.EndDate, f.InfoPublDate, f.NPParentCompanyOwners, 2
            FROM dbo.LC_STIBIncomeState f
            JOIN dbo.SecuMain s ON f.CompanyCode=s.CompanyCode
            WHERE f.EndDate>='{start}' AND f.InfoPublDate<'{cutoff}'
              AND f.IfMerged=1 AND f.IfAdjusted=2 AND f.IfComplete=1
              AND s.SecuCategory=1 AND s.SecuMarket IN (83,90)
            UNION ALL
            SELECT f.ID, s.SecuCode, f.EndDate, f.InfoPublDate,
                   f.NPParentCompanyOwners, 1
            FROM dbo.DZ_FSPerformedLetters f
            JOIN dbo.SecuMain s ON f.CompanyCode=s.CompanyCode
            WHERE f.EndDate>='{start}' AND f.InfoPublDate<'{cutoff}'
              AND s.SecuCategory=1 AND s.SecuMarket IN (83,90)
            UNION ALL
            SELECT f.ID, s.SecuCode, f.EndDate, f.InfoPublDate,
                   (f.EProfitFloor+f.EProfitCeiling)/2.0, 0
            FROM dbo.DZ_PerformanceForecast f
            JOIN dbo.SecuMain s ON f.CompanyCode=s.CompanyCode
            WHERE f.EndDate>='{start}' AND f.InfoPublDate<'{cutoff}'
              AND f.ForecastObject=10
              AND s.SecuCategory=1 AND s.SecuMarket IN (83,90)
        """
        reports = (pl.read_database(sql, self.connection, infer_schema_length=None)
            # 统一六位证券代码、日期和利润数值类型。
            .with_columns(pl.col("tick").cast(pl.String).str.strip_chars().str.zfill(6),
                          pl.col("end_date", "publish_date").cast(pl.Datetime).dt.date(),
                          pl.col("profit").cast(pl.Float64))
            # 排除无效利润、空代码或披露日，仅保留季度末月份对应报告。
            .filter(pl.col("profit").is_finite() & pl.col("tick").is_not_null()
                    & (pl.col("publish_date") < cutoff)
                    & pl.col("publish_date").is_not_null()
                    & pl.col("end_date").dt.month().is_in([3,6,9,12]))
            # 将报告期编码为连续季度编号，便于回溯和同比匹配。
            .with_columns((pl.col("end_date").dt.year()*4
                           + pl.col("end_date").dt.month()//3-1).cast(pl.Int32).alias("period"))
            # 同日同报告期按来源优先级、记录编号保留最后一条。
            .sort(["tick", "period", "publish_date", "priority", "id"])
            .unique(["tick", "period", "publish_date"], keep="last", maintain_order=True)
            # 高优先级来源出现后，剔除随后披露的低优先级来源。
            .with_columns(pl.col("priority").cum_max().over(["tick", "period"]).alias("_priority"))
            .filter(pl.col("priority") == pl.col("_priority")).drop("_priority"))
        # 先计算全部有效披露事件，最后才筛选日频最新值。
        profit = quarterly_history(reports, params.history_quarters + 5)
        if params.export_dir is not None:
            path = Path(params.export_dir)
            path.mkdir(parents=True, exist_ok=True)
            reports.write_parquet(path / f"reports_{year}.parquet")
            reports.select("tick", "period", "publish_date", "priority", "id").with_columns(
                [pl.Series(f"q{i}", profit[:, i]) for i in range(profit.shape[1])]
            ).write_parquet(path / f"quarterly_{year}.parquet")
        self._events[key] = reports.select(
            "tick", "period", "priority", "publish_date", "id"
        ).with_columns(pl.Series("value", standardized_surprise(profit, params)))
        if hasattr(self, "configs"):
            self._events[key] = self._events[key].with_columns([
                pl.Series(variant_name(c), standardized_surprise(profit, c)) for c in self.configs
            ])
        return latest_events(self._events[key], asof)

    def calculate(self, asof, params, external=None, *, half_pos=np.inf, half_neg=np.inf, decay_stage="before"):
        # 保留事件级利润缓存，日频只更新动量和截面回归；信号最早次日执行。
        out = np.full(self.axis.tick_count, np.nan, dtype=np.float32)
        if external.is_empty():
            return out
        day = pd.Timestamp(asof)
        if self._benchmark_year != day.year:
            index = pl.read_database(f"""
                SELECT q.TradingDay day, q.ClosePrice close_price
                FROM QT_IndexQuote q JOIN SecuMain s ON q.InnerCode=s.InnerCode
                WHERE s.SecuCode='000905' AND s.SecuCategory=4
                  AND q.TradingDay<'{day.year + 1}-01-01'
                ORDER BY q.TradingDay
            """, self.connection, infer_schema_length=None)
            rows = np.searchsorted(index["day"].cast(pl.Date).to_numpy(),
                                   self.axis.trade_dates, side="right") - 1
            self._benchmark = np.full(len(rows), np.nan)
            valid = rows >= 0
            self._benchmark[valid] = index["close_price"].cast(pl.Float64).to_numpy()[rows[valid]]
            self._benchmark_year = day.year

        dates = self.axis.trade_dates
        today = self.axis.date_position(asof)
        starts = np.searchsorted(dates, external["publish_date"].to_numpy(), side="right") - 1
        cols = np.array([self.axis._tick_positions.get(t, -1) for t in external["tick"]], dtype=np.intp)
        values = external["value"].to_numpy()
        # 按原始 SUE 的符号选择自然日半衰期；inf 表示不衰减。
        age = (np.datetime64(day.date()) - external["publish_date"].to_numpy()).astype("timedelta64[D]").astype(float)
        if decay_stage == "before":
            values = decay_signal(values, age, half_pos, half_neg)
        valid = (cols >= 0) & (starts >= 60) & (starts <= today) & np.isfinite(values)
        cols, starts, values = cols[valid], starts[valid], values[valid]
        valid = self.localdata.load("basic/tradable_t")[today, cols] == 1
        cols, starts, values = cols[valid], starts[valid], values[valid]
        if len(values) <= 3:
            return out
        close = self.localdata.load("d_essentials/close_adj")
        benchmark = self._benchmark
        # 非交易日披露向前映射；两段收益均不读取 T 日之后的行情。
        with np.errstate(divide="ignore", invalid="ignore"):
            before = np.log(close[starts, cols] / close[starts - 60, cols]) - np.log(benchmark[starts] / benchmark[starts - 60])
            after = np.log(close[today, cols] / close[starts, cols]) - np.log(benchmark[today] / benchmark[starts])
        valid = np.isfinite(before) & np.isfinite(after)
        cols, values, before, after = (
            v[valid] for v in (cols, values, before, after))
        if len(values) <= 3:
            return out
        # 仅在可交易截面联合剥离两段动量；变换、中性化和标准化交给检测框架。
        x = np.column_stack((np.ones(len(values)), before, after))
        residual = values - x @ np.linalg.lstsq(x, values, rcond=None)[0]
        if decay_stage == "after":
            # cols 与 age 原始顺序可能不同；从有效事件索引重新取得披露年龄。
            ages = np.full(self.axis.tick_count, np.nan)
            all_cols = np.array([self.axis._tick_positions.get(t, -1) for t in external["tick"]], dtype=np.intp)
            known = all_cols >= 0
            ages[all_cols[known]] = age[known]
            residual = decay_signal(residual, ages[cols], half_pos, half_neg)
        out[cols] = residual
        return out




# -------- 一键实验：复用年度 PIT 数据及每日行情 --------
INDUSTRY_FIELD = "industry/industry"
MARKET_CAP_FIELD = "d_essentials/circ_mv"  # 若本地字段不同，修改此处或命令行参数


def configs_for_test():
    return [TSSUEConfig(scale_method="std"), TSSUEConfig(scale_method="ridge", scale_floor=.05)]


def decay_signal(values, age, hp, hn):
    """按输入信号符号选择自然日半衰期；inf 表示无衰减。"""
    return values * np.exp2(-age / np.where(values >= 0, hp, hn))


def decay_cases(configs, asymmetric=True):
    pairs = [(h, h) for h in (6, 12, 24, 45)]
    if asymmetric:
        pairs += [(6, 12), (12, 6), (12, 24), (24, 12),
                  (np.inf, 12), (12, np.inf), (24, np.inf), (np.inf, 24)]
    def label(h):
        return "none" if np.isinf(h) else str(h)
    cases = []
    for c in configs:
        cases.append((f"{variant_name(c)}_none", c, np.inf, np.inf, "before"))
        for stage in ("before", "after"):
            for hp, hn in pairs:
                cases.append((f"{variant_name(c)}_{stage}_p{label(hp)}_n{label(hn)}", c, hp, hn, stage))
    return cases


def variant_name(p):
    if p.scale_method in ("std", "rms"):
        return p.scale_method
    if p.scale_method == "shrink":
        return f"shrink_{p.shrink_weight:g}_{p.prior_ratio:g}"
    return f"{p.scale_method}_{p.scale_floor:g}"


class ExperimentFactor(TSSUEFactor):
    """每年仅取一次财报并构造一次 PIT 季度序列，缓存所有版本的事件值。"""
    def __init__(self, configs, **kwargs):
        self.configs = configs
        super().__init__(configs[0], **kwargs)

    def fetch_all(self, asof):
        # 原 fetch 的年度缓存包含全部版本，日频只选一次最新事件。
        return self.fetch(asof, self.configs[0])


def preprocess(values, industry, cap):
    """asinh -> 行业哑变量与 log 市值联合回归 -> 截面 zscore。"""
    out = np.full(len(values), np.nan)
    valid = np.isfinite(values) & np.isfinite(cap) & (cap > 0) & pd.notna(industry)
    if valid.sum() < 10:
        return out
    y = np.arcsinh(values[valid])
    codes, _ = pd.factorize(industry[valid])
    n = np.bincount(codes)
    x = np.log(cap[valid])
    # 行业内去均值，等价于带行业固定效应的联合回归。
    y -= np.bincount(codes, weights=y)[codes] / n[codes]
    x -= np.bincount(codes, weights=x)[codes] / n[codes]
    xx = x @ x
    if xx > 0:
        y -= x * ((x @ y) / xx)
    sd = y.std()
    if sd > 0:
        out[valid] = y / sd
    return out


def group_stats(alpha, ret, groups=10):
    """T日分组，不用未来收益决定排序；缺失实现收益不补零。"""
    valid = np.flatnonzero(np.isfinite(alpha))
    result = np.full(groups, np.nan)
    if len(valid) < groups:
        return result, np.nan, np.nan, np.nan, np.nan, np.nan
    ordered = valid[np.argsort(alpha[valid], kind="stable")]
    for i, idx in enumerate(np.array_split(ordered, groups)):
        r = ret[idx]
        if np.isfinite(r).any():
            result[i] = np.nanmean(r)
    benchmark = np.nanmean(ret[valid]) if np.isfinite(ret[valid]).any() else np.nan
    mask = np.isfinite(alpha) & np.isfinite(ret)
    a, r = pd.Series(alpha[mask]), pd.Series(ret[mask])
    ic = a.corr(r) if len(a) > 2 and a.nunique() > 1 and r.nunique() > 1 else np.nan
    rankic = a.rank().corr(r.rank()) if np.isfinite(ic) else np.nan
    def side_ic(sign):
        sub = a > 0 if sign > 0 else a < 0
        return a[sub].corr(r[sub]) if sub.sum() > 2 and a[sub].nunique() > 1 and r[sub].nunique() > 1 else np.nan
    return result - benchmark, .5 * (result[-1] - result[0]), ic, rankic, side_ic(1), side_ic(-1)


def performance(r):
    r = pd.Series(r).dropna()
    if r.empty:
        return {}
    nav = (1+r).cumprod()
    dd = nav / nav.cummax().clip(lower=1) - 1
    ann = nav.iloc[-1] ** (252/len(r)) - 1 if (1+r).gt(0).all() else np.nan
    vol = r.std() * np.sqrt(252)
    mdd = -dd.min()
    return dict(days=len(r), cumulative=nav.iloc[-1]-1, annual_return=ann,
                annual_vol=vol, sharpe=r.mean()*252/vol if vol>0 else np.nan,
                max_drawdown=mdd, calmar=ann/mdd if mdd>0 else np.nan,
                daily_win_rate=(r>0).mean())


def run_experiment(root=None, start="2021-10-01", end="2026-09-30", *,
                   output="tssue_asymmetric_experiment", industry_field=INDUSTRY_FIELD,
                   market_cap_field=MARKET_CAP_FIELD, common_sample=True, asymmetric=True):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_jy_conn
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    configs = configs_for_test()
    cases = decay_cases(configs, asymmetric)
    names = [case[0] for case in cases]
    denom_names = [variant_name(c) for c in configs]
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([(n, variant_name(c), hp, hn, stage) for n,c,hp,hn,stage in cases],
                 columns=["version","denominator","half_pos","half_neg","stage"]).to_csv(output/"cases.csv", index=False)
    connection = get_jy_conn()
    records = {n: [] for n in names}
    try:
        with DataPool(ROOT if root is None else root, asset="stock") as data:
            factor = ExperimentFactor(configs, localdata=data, connection=connection)
            dates = np.asarray(factor.axis.trade_dates, dtype="datetime64[D]")
            # load() 返回包含预留行列的物理矩阵；read() 返回有效轴视图。
            def valid_field(field):
                arr = data.read(field, end_date=factor.axis.date_count - 1,
                                start_date=0, copy=False)
                expected = (factor.axis.date_count, factor.axis.tick_count)
                if arr.shape != expected:
                    raise ValueError(f"{field}: shape {arr.shape}, expected {expected}")
                return arr

            close = valid_field("d_essentials/close_adj")
            industry = valid_field(industry_field)
            cap = valid_field(market_cap_field)
            rows = np.flatnonzero((dates >= np.datetime64(start)) & (dates <= np.datetime64(end)))
            rows = rows[(rows+2 < len(dates)) & (dates[np.minimum(rows+2,len(dates)-1)] <= np.datetime64(end))]
            if not len(rows):
                raise ValueError("No eligible dates")
            for t in rows:
                day = pd.Timestamp(dates[t])
                events = factor.fetch_all(day)
                if common_sample and not events.is_empty():
                    events = events.filter(pl.all_horizontal([pl.col(n).is_finite() for n in denom_names]))
                raw = []
                for n, config, hp, hn, stage in cases:
                    e = events.with_columns(pl.col(variant_name(config)).alias("value"))
                    raw.append(factor.calculate(day, config, e, half_pos=hp, half_neg=hn, decay_stage=stage))
                raw = np.asarray(raw, dtype=float)
                # 对照实验默认所有版本共用有效股票池。
                if common_sample:
                    raw[:, ~np.isfinite(raw).all(axis=0)] = np.nan
                with np.errstate(divide="ignore", invalid="ignore"):
                    p1 = np.asarray(close[t+1], dtype=float)
                    p2 = np.asarray(close[t+2], dtype=float)
                    ret = np.where((p1>0)&(p2>0), p2/p1-1, np.nan)
                ret[~np.isfinite(ret)] = np.nan
                for n, v in zip(names, raw):
                    alpha = preprocess(v, np.asarray(industry[t]), np.asarray(cap[t], dtype=float))
                    g, ls, ic, ric, pic, nic = group_stats(alpha, ret)
                    records[n].append([day, *g, ls, ic, ric, pic, nic, np.isfinite(alpha).mean()])
    finally:
        connection.close(); get_jy_conn.cache_clear()
    stats, curves, group_totals, long_curves, short_curves = [], {}, {}, {}, {}
    annual = []
    for n, rec in records.items():
        gcols = [f"G{i}" for i in range(1,11)]
        df = pd.DataFrame(rec, columns=["date", *gcols, "LS", "IC", "RankIC", "PosIC", "NegIC", "coverage"]).set_index("date")
        df.to_csv(output/f"daily_{n}.csv")
        for year, sub in df.groupby(df.index.year):
            annual.append(dict(version=n, year=year, **performance(sub.LS),
                               G1=sub.G1.sum(min_count=1), G10=sub.G10.sum(min_count=1)))
        fig, ax = plt.subplots(figsize=(11,5))
        df[gcols].cumsum().plot(ax=ax)
        ax.set(title=f"TSSUE {n}: cumulative group excess returns", ylabel="Cumulative excess return")
        fig.tight_layout(); fig.savefig(output/f"groups_{n}.png", dpi=160); plt.close(fig)
        curves[n] = (1+df.LS).cumprod()
        group_totals[n] = df[gcols].sum(min_count=1)
        long_curves[n] = (.5 * df.G10).cumsum()
        short_curves[n] = (-.5 * df.G1).cumsum()
        ric = df.RankIC
        stats.append(dict(version=n, **performance(df.LS), IC=df.IC.mean(), RankIC=ric.mean(),
                          RankICIR=ric.mean()/ric.std() if ric.std()>0 else np.nan,
                          PosIC=df.PosIC.mean(), NegIC=df.NegIC.mean(),
                          PosICIR=df.PosIC.mean()/df.PosIC.std() if df.PosIC.std()>0 else np.nan,
                          NegICIR=df.NegIC.mean()/df.NegIC.std() if df.NegIC.std()>0 else np.nan,
                          G1=df.G1.sum(min_count=1), G2=df.G2.sum(min_count=1),
                          G10=df.G10.sum(min_count=1), G1_minus_G2=(df.G1-df.G2).sum(min_count=1),
                          long_contribution=(.5*df.G10).sum(min_count=1),
                          short_contribution=(-.5*df.G1).sum(min_count=1),
                          monotonicity=pd.Series(np.arange(1,11), index=gcols).corr(group_totals[n], method="spearman"),
                          coverage=df.coverage.mean()))
    table = pd.DataFrame(stats).set_index("version").sort_values("sharpe", ascending=False)
    table.to_csv(output/"performance.csv")
    pd.DataFrame(annual).to_csv(output/"annual_performance.csv", index=False)
    fig, ax = plt.subplots(figsize=(13,7)); pd.DataFrame(curves).plot(ax=ax)
    ax.set(title="TSSUE denominator and decay: long-short NAV", ylabel="NAV")
    fig.tight_layout(); fig.savefig(output/"long_short.png", dpi=160); plt.close(fig)
    totals = pd.DataFrame(group_totals).T
    totals.to_csv(output/"group_totals.csv")
    for filename, frame, title, ylabel in (
        ("group_comparison.png", totals.T, "Cumulative excess by group", "Cumulative excess return"),
        ("long_contribution.png", pd.DataFrame(long_curves), "Long leg (50%): cumulative excess contribution", "Contribution"),
        ("short_contribution.png", pd.DataFrame(short_curves), "Short leg (50%): cumulative excess contribution", "Contribution"),
    ):
        fig, ax = plt.subplots(figsize=(13, 7))
        frame.plot(ax=ax)
        ax.set(title=title, ylabel=ylabel)
        fig.tight_layout(); fig.savefig(output/filename, dpi=160); plt.close(fig)
    for denom in denom_names:
        for stage in ("before", "after"):
            subset = [n for n in names if n == f"{denom}_none" or n.startswith(f"{denom}_{stage}_")]
            for suffix, frame in (("ls", pd.DataFrame(curves)), ("groups", totals.T),
                                  ("long", pd.DataFrame(long_curves)), ("short", pd.DataFrame(short_curves))):
                fig, ax = plt.subplots(figsize=(13,7))
                frame[subset].plot(ax=ax)
                ax.set(title=f"TSSUE {denom} {stage}: {suffix}")
                fig.tight_layout(); fig.savefig(output/f"compare_{denom}_{stage}_{suffix}.png", dpi=160); plt.close(fig)
    print(table.to_string()); return table


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2021-10-01")
    parser.add_argument("--end", default="2026-09-30")
    parser.add_argument("--output", default="tssue_asymmetric_experiment")
    parser.add_argument("--industry-field", default=INDUSTRY_FIELD)
    parser.add_argument("--market-cap-field", default=MARKET_CAP_FIELD)
    parser.add_argument("--root", default=None)
    parser.add_argument("--native-coverage", action="store_true")
    parser.add_argument("--symmetric-only", action="store_true", help="only test symmetric half-lives")
    args = parser.parse_args()
    run_experiment(root=args.root, start=args.start, end=args.end, output=args.output,
                   industry_field=args.industry_field, market_cap_field=args.market_cap_field,
                   common_sample=not args.native_coverage, asymmetric=not args.symmetric_only)
