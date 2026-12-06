"""PAFR time-decay ablation: shared PIT reports, pair construction and momentum.
Natural-day half-lives; zero means no decay. Before/after event-level OLS.
The sign for asymmetric decay is taken from AFR (before) or residual (after).
"""
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import polars as pl

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

INDUSTRY_FIELD = 'industry/industry'
MARKET_CAP_FIELD = 'd_essentials/circ_mv'

@dataclass(frozen=True)
class Case:
    name: str
    method: str
    clip: str = 'none'
    lam: float = .05
    stage: str = "none"
    positive: float = 0.
    negative: float = 0.


def cases_for_test(lam=.05, full=False):
    """Cross clipping and decay, with additional positive-only decay tests."""
    specs = [("base", "fixed"), ("base", "mad"), ("base", "quantile"), ("ridge", "mad")]
    schedule = [("none", 0, 0), ("after", 12, 24), ("after", 0, 12),
                ("after", 24, 12), ("after", 45, 45), ("after", 6, 0),
                ("after", 12, 0), ("after", 24, 0), ("after", 45, 0),
                ("before", 24, 24), ("after", 12, 12)]
    if full:
        specs.append(("ridge", "fixed"))
        schedule += [("after", 24, 24), ("after", 6, 12), ("after", 12, 6),
                     ("after", 45, 12), ("after", 0, 24)]
    return [Case(f"{method}_{clip}_{stage}_p{hp}_n{hn}", method, clip, lam, stage, hp, hn)
            for method, clip in specs for stage, hp, hn in schedule]


def decay(values, age, case):
    """Non-normalized attenuation; aggregation remains institution equal-weight."""
    h = np.where(values >= 0, case.positive, case.negative)
    exponent = np.divide(-age, h, out=np.zeros_like(age, dtype=float), where=h > 0)
    return values * np.exp2(exponent)


def denominator(p0, p1, level, case):
    a = np.abs(p0)
    e = case.lam * level
    if case.method == 'base': return a
    if case.method == 'sym': return (a + np.abs(p1)) / 2
    if case.method == 'scale': return level
    if case.method == 'floor': return np.maximum(a, e)
    if case.method == 'ridge': return np.hypot(a, e)
    if case.method == 'add': return a + e
    if case.method == 'l4': return np.sqrt(np.hypot(a*a, e*e))
    raise ValueError(case.method)


def revision(p0, p1, level, case):
    d = denominator(p0, p1, level, case)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        v = np.divide(p1-p0, d, out=np.full(len(p0), np.nan), where=(d>0)&np.isfinite(d))
    if case.method == 'sym':
        v[(p0 == 0) & (p1 == 0)] = 0.
    v[~np.isfinite(v)] = np.nan
    return v


def clip_values(v, method):
    if method == 'none' or not len(v): return v
    if method == 'fixed': return np.clip(v, -.25, .25)
    if method == 'quantile': return np.clip(v, *np.quantile(v, [.01,.99]))
    if method == 'mad':
        med = np.median(v); mad = 1.4826*np.median(np.abs(v-med))
        # Degenerate MAD: fall back to percentile bounds, not a constant signal.
        return np.clip(v, med-5*mad, med+5*mad) if mad>0 else np.clip(v,*np.quantile(v,[.01,.99]))
    raise ValueError(method)


def _datetime(column):
    text = pl.col(column).cast(pl.String)
    return pl.coalesce(text.str.to_datetime('%Y-%m-%d %H:%M:%S%.f', strict=False),
                       text.str.to_datetime('%Y-%m-%d', strict=False)).alias(column)


class PAFRExperiment:
    def __init__(self, data, connection, benchmark_connection, lookback=90, history=183, min_institutions=3):
        self.data, self.axis = data, data.axis
        self.connection, self.benchmark_connection = connection, benchmark_connection
        self.lookback, self.history, self.min_institutions = lookback, history, min_institutions
        self.year, self.pair_key = None, None
        self.close = data.load('d_essentials/close_adj')

    def load_year(self, year):
        start = pd.Timestamp(year,1,1).date()-timedelta(days=self.history)
        end = pd.Timestamp(year+1,1,1).date()
        # Exactly the original annual forecast universe (including its year boundary).
        sql = f"""
            SELECT f.id, f.report_id, f.stock_code, f.organ_id, ra.author_id, f.report_year,
                   f.create_date, f.entrytime, f.forecast_np
            FROM rpt_forecast_stk f WITH (INDEX(idx_create_date))
            INNER HASH JOIN rpt_report_author ra ON ra.report_id=f.report_id
            WHERE f.report_year=YEAR(f.create_date) AND f.report_quarter=4
              AND f.create_date>='{start}' AND f.create_date<'{end}'
              AND f.forecast_np IS NOT NULL
              AND (f.reliability>=5 OR f.reliability IS NULL)
        """
        self.reports = pl.read_database(sql,self.connection,infer_schema_length=None).with_columns(
            pl.col('stock_code').cast(pl.String).str.strip_chars().str.zfill(6).alias('tick'),
            _datetime('create_date'),_datetime('entrytime'),pl.col('forecast_np').cast(pl.Float64,strict=False)
        ).filter(pl.col('forecast_np').is_finite() & pl.col('author_id').is_not_null() & pl.col('organ_id').is_not_null())
        index = pl.read_database(f"""
            SELECT q.TradingDay day, q.ClosePrice close_price
            FROM QT_IndexQuote q JOIN SecuMain s ON q.InnerCode=s.InnerCode
            WHERE s.SecuCode='000905' AND s.SecuCategory=4 AND q.TradingDay<'{end}'
            ORDER BY q.TradingDay
        """,self.benchmark_connection,infer_schema_length=None)
        rows = np.searchsorted(index['day'].cast(pl.Date).to_numpy(), self.axis.trade_dates,side='right')-1
        self.benchmark = np.full(len(rows),np.nan)
        valid=rows>=0
        self.benchmark[valid]=index['close_price'].cast(pl.Float64).to_numpy()[rows[valid]]
        self.year,self.pair_key=year,None

    def events(self, day):
        day=pd.Timestamp(day).date()
        if self.year != day.year: self.load_year(day.year)
        cutoff=pd.Timestamp(day+timedelta(days=1)).to_pydatetime()
        available=self.reports.filter((pl.col('create_date')<cutoff)&(pl.col('entrytime')<cutoff))
        if self.pair_key != available.height:
            keys=['tick','author_id','report_year']
            self.clean=(available.sort([*keys,'create_date','entrytime','report_id','id'])
                        .unique(['report_id','tick','organ_id','author_id','report_year'],keep='last',maintain_order=True))
            self.pairs=self.clean.with_columns(pl.col('forecast_np').shift(1).over(keys).alias('prior_np'),
                    pl.col('create_date').shift(1).over(keys).alias('prior_date')).filter(pl.col('prior_np').is_finite())
            self.pair_key=available.height
        hist=day-timedelta(days=self.history)
        # Latest report per institution (not per author); identical author rows do not overweight S.
        scale=(self.clean.filter(pl.col('create_date').dt.date()>=hist)
               .sort(['tick','report_year','organ_id','create_date','entrytime','report_id','id'])
               .unique(['tick','report_year','organ_id'],keep='last')
               .group_by('tick','report_year').agg(pl.col('forecast_np').abs().median().alias('level')))
        return self.pairs.filter((pl.col('create_date').dt.date()>=day-timedelta(days=self.lookback)) &
                   (pl.col('create_date').dt.date()>=hist)&(pl.col('prior_date').dt.date()>=hist)).join(scale,on=['tick','report_year'],how='left')

    def calculate_all(self, day, cases, common=True):
        out=np.full((len(cases), self.axis.tick_count),np.nan)
        diag=np.full((len(cases),4),np.nan)
        e=self.events(day)
        if e.is_empty(): return out,diag
        cols=np.array([self.axis._tick_positions.get(t,-1) for t in e['tick']],dtype=np.intp)
        dates=self.axis.trade_dates; today=self.axis.date_position(day)
        starts=np.searchsorted(dates,e['prior_date'].to_numpy().astype('datetime64[D]'),side='right')-1
        ends=np.searchsorted(dates,e['create_date'].to_numpy().astype('datetime64[D]'),side='right')-1
        valid=(cols>=0)&(starts>=0)&(ends>=starts)&(ends<=today)
        e=e.filter(pl.Series(valid)); cols,starts,ends=cols[valid],starts[valid],ends[valid]
        if e.is_empty(): return out,diag
        p0,p1,p2=(np.asarray(self.close[r,cols],dtype=float) for r in (starts,ends,today))
        b0,b1,b2=self.benchmark[starts],self.benchmark[ends],self.benchmark[today]
        with np.errstate(divide='ignore',invalid='ignore'):
            between=np.log(p1/p0)-np.log(b1/b0); post=np.log(p2/p1)-np.log(b2/b1)
        valid=(p0>0)&(p1>0)&(p2>0)&(b0>0)&(b1>0)&(b2>0)&np.isfinite(between)&np.isfinite(post)
        # Keep original pre-price institutional gate below; retain event validity for all versions.
        old=e['prior_np'].to_numpy(); new=e['forecast_np'].to_numpy(); level=e['level'].to_numpy()
        vals=np.stack([revision(old,new,level,c) for c in cases])
        common_event=np.isfinite(vals).all(axis=0) if common else None
        age = (np.datetime64(pd.Timestamp(day).date()) - e["create_date"].to_numpy().astype("datetime64[D]")).astype("timedelta64[D]").astype(float)
        for i,c in enumerate(cases):
            m=common_event.copy() if common else np.isfinite(vals[i])
            # Same gate as original PAFR: >=3 institutions before price validity and author dedup.
            sub=e.filter(pl.Series(m)).with_row_index('_j')
            eligible=sub.filter(pl.col('organ_id').n_unique().over('tick')>=self.min_institutions)['_j'].to_numpy()
            selected=np.flatnonzero(m)[eligible]
            selected=selected[valid[selected]]
            if len(selected)<3: continue
            y0=vals[i,selected]; y=clip_values(y0,c.clip)
            x=np.column_stack([np.ones(len(selected)),between[selected],post[selected]])
            # Fixed clipping is applied before decay in every case.
            target = decay(y, age[selected], c) if c.stage == "before" else y
            residual=target-x@np.linalg.lstsq(x,target,rcond=None)[0] if len(y)>3 else target.copy()
            if c.stage == "after":
                residual = decay(residual, age[selected], c)
            # Filter using original row order; selected is sorted.
            mask=np.zeros(e.height,dtype=bool); mask[selected]=True
            stock=(e.filter(pl.Series(mask)).with_columns(pl.Series('residual',residual))
                   .sort(['tick','author_id','create_date','entrytime','report_id','id'])
                   .unique(['tick','author_id'],keep='last',maintain_order=True)
                   .group_by('tick','organ_id').agg(pl.col('residual').mean())
                   .group_by('tick').agg(pl.col('residual').mean()))
            positions=[self.axis._tick_positions[t] for t in stock['tick']]
            out[i,positions]=stock['residual'].to_numpy()
            diag[i]=[len(y),np.mean(y!=y0),np.mean(old[selected]==0),np.quantile(np.abs(y0),.99)]
        if common: out[:,~np.isfinite(out).all(axis=0)]=np.nan
        return out,diag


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
                   output="pafr_joint_experiment", industry_field=INDUSTRY_FIELD,
                   market_cap_field=MARKET_CAP_FIELD, common_sample=True, lam=.05, full=False):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_jy_conn, get_zyyx_conn
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("lam must be finite and positive")
    cases=cases_for_test(lam=lam, full=full)
    names=[c.name for c in cases]
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([vars(c) for c in cases]).to_csv(output/"cases.csv", index=False)
    records={n:[] for n in names}
    connection=get_zyyx_conn()
    benchmark_connection=None
    try:
        benchmark_connection=get_jy_conn()
        with DataPool(ROOT if root is None else root,asset="stock") as data:
            factor=PAFRExperiment(data,connection,benchmark_connection)
            dates=np.asarray(data.axis.trade_dates,dtype="datetime64[D]")
            def field(name):
                arr=data.read(name,end_date=data.axis.date_count-1,start_date=0,copy=False)
                expected=(data.axis.date_count,data.axis.tick_count)
                if arr.shape!=expected: raise ValueError(f"{name}: {arr.shape} != {expected}")
                return arr
            close=field("d_essentials/close_adj"); industry=field(industry_field); cap=field(market_cap_field)
            rows=np.flatnonzero((dates>=np.datetime64(start))&(dates<=np.datetime64(end)))
            rows=rows[rows+2<len(dates)]; rows=rows[dates[rows+2]<=np.datetime64(end)]
            if not len(rows): raise ValueError("No eligible dates")
            for j,t in enumerate(rows):
                day=pd.Timestamp(dates[t]); raw,diag=factor.calculate_all(day,cases,common_sample)
                with np.errstate(divide="ignore",invalid="ignore"):
                    p1=np.asarray(close[t+1],dtype=float); p2=np.asarray(close[t+2],dtype=float)
                    ret=np.where((p1>0)&(p2>0),p2/p1-1,np.nan)
                ret[~np.isfinite(ret)]=np.nan
                alphas=np.stack([preprocess(v,np.asarray(industry[t]),np.asarray(cap[t],dtype=float)) for v in raw])
                if common_sample: alphas[:,~np.isfinite(alphas).all(axis=0)]=np.nan
                for i,n in enumerate(names):
                    alpha=alphas[i]; g,ls,ic,ric,pic,nic=group_stats(alpha,ret)
                    records[n].append([day,*g,ls,ic,ric,pic,nic,np.isfinite(alpha).mean(),*diag[i]])
                if j%20==0 or j==len(rows)-1: print(f"{j+1}/{len(rows)} {day.date()}",flush=True)
    finally:
        connection.close(); get_zyyx_conn.cache_clear()
        if benchmark_connection is not None: benchmark_connection.close(); get_jy_conn.cache_clear()
    stats, curves, group_totals, long_curves, short_curves = [], {}, {}, {}, {}
    annual = []
    for n, rec in records.items():
        gcols = [f"G{i}" for i in range(1,11)]
        df = pd.DataFrame(rec, columns=["date", *gcols, "LS", "IC", "RankIC", "PosIC", "NegIC", "coverage", "events", "clip_ratio", "zero_prior_ratio", "raw_abs_p99"]).set_index("date")
        df.to_csv(output/f"daily_{n}.csv")
        for year, part in df.groupby(df.index.year):
            annual.append(dict(version=n, year=year, **performance(part.LS),
                               RankIC=part.RankIC.mean(), G1=part.G1.sum(min_count=1),
                               G2=part.G2.sum(min_count=1), G10=part.G10.sum(min_count=1)))
        fig, ax = plt.subplots(figsize=(11,5))
        df[gcols].cumsum().plot(ax=ax)
        ax.set(title=f"PAFR {n}: cumulative group excess returns", ylabel="Cumulative excess return")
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
                          monotonicity=df[gcols].sum(min_count=1).rank().corr(pd.Series(range(1,11),index=gcols)),
                          long_excess_ir=df.G10.mean()/df.G10.std()*np.sqrt(252) if df.G10.std()>0 else np.nan,
                          short_excess_ir=-df.G1.mean()/df.G1.std()*np.sqrt(252) if df.G1.std()>0 else np.nan,
                          coverage=df.coverage.mean(), events=df.events.mean(), clip_ratio=df.clip_ratio.mean(),
                          zero_prior_ratio=df.zero_prior_ratio.mean(), raw_abs_p99=df.raw_abs_p99.mean()))
    table = pd.DataFrame(stats).set_index("version").sort_values("sharpe", ascending=False)
    table.to_csv(output/"performance.csv")
    pd.DataFrame(annual).to_csv(output/"annual_performance.csv", index=False)
    fig, ax = plt.subplots(figsize=(13,7)); pd.DataFrame(curves).plot(ax=ax)
    ax.set(title="PAFR time decay: long-short NAV", ylabel="NAV")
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
    # Separate families so 44+ curves do not obscure the comparison.
    for method, clip in sorted({(c.method,c.clip) for c in cases}):
        family = f"{method}_{clip}"
        subset = [c.name for c in cases if (c.method,c.clip)==(method,clip)]
        for suffix, frame, ylabel in (
            ("groups", totals.loc[subset].T, "Cumulative group excess"),
            ("long", pd.DataFrame(long_curves)[subset], "Long excess contribution"),
            ("short", pd.DataFrame(short_curves)[subset], "Short excess contribution"),
            ("ls", pd.DataFrame(curves)[subset], "NAV"),
        ):
            fig, ax = plt.subplots(figsize=(12,6))
            frame.rename(columns=lambda n:n[len(family)+1:]).plot(ax=ax)
            ax.set(title=f"{family}: {suffix}", ylabel=ylabel)
            fig.tight_layout(); fig.savefig(output/f"compare_{family}_{suffix}.png",dpi=150); plt.close(fig)
    table.sort_values("G10",ascending=False).to_csv(output/"rank_by_long.csv")
    table.sort_values("PosICIR",ascending=False).to_csv(output/"rank_by_posicir.csv")
    print(table.to_string()); return table


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--start",default="2021-10-01")
    parser.add_argument("--end",default="2026-09-30")
    parser.add_argument("--output",default="pafr_joint_experiment")
    parser.add_argument("--root",default=None)
    parser.add_argument("--industry-field",default=INDUSTRY_FIELD)
    parser.add_argument("--market-cap-field",default=MARKET_CAP_FIELD)
    parser.add_argument("--native-coverage",action="store_true")
    parser.add_argument("--lam",type=float,default=.05)
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    run_experiment(root=args.root,start=args.start,end=args.end,output=args.output,
                   industry_field=args.industry_field,market_cap_field=args.market_cap_field,
                   common_sample=not args.native_coverage,lam=args.lam,full=args.full)
