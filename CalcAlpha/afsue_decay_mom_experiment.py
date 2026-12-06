"""AFSUE Q1_RIDGE05：时间衰减与联合动量剔除实验（不写 factor_pool）。
放在 CalcAlpha/ 下，生产版 afsue.py 放在 CalcAlpha/myowns/ 下。
同一年度事件缓存、同一可用截面，交易日半衰期，T+1 至 T+2 收盘收益。
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import polars as pl

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.afsue import AFSUEConfig, AFSUEFactor

# 正/负半衰期，inf = 不衰减。before/after 表示相对联合 OLS 的先后顺序。
HALVES = {
    "decay10": (10., 10.), "decay20": (20., 20.), "decay40": (40., 40.),
    "asym12_24": (12., 24.), "asym24_12": (24., 12.),
    "asyminf_12": (np.inf, 12.),
}
CASES = [("base", np.inf, np.inf, "none"), ("mom", np.inf, np.inf, "before")]
for label, (hp, hn) in HALVES.items():
    CASES.extend([(label, hp, hn, "none"),
                  (label + "_mom", hp, hn, "before"),
                  ("mom_" + label, hp, hn, "after")])
NAMES = [case[0] for case in CASES]


def decay(values, age, hp, hn):
    return values * np.exp2(-age / np.where(values < 0, hn, hp))


def daily_signals(events, axis, dates, today, close, benchmark, industry, cap):
    """原始事件值 -> 同一截面各版本；不使用未来收益筛选或回归。"""
    raw = np.full((len(NAMES), axis.tick_count), np.nan)
    cols = np.array([axis._tick_positions.get(t, -1) for t in events["tick"]], dtype=np.intp)
    values = events["value"].to_numpy().astype(float)
    starts = np.searchsorted(dates, events["publish_date"].to_numpy().astype("datetime64[D]"), side="right") - 1
    valid = (cols >= 0) & np.isfinite(values)
    base_count = int(valid.sum())
    valid &= (starts >= 60) & (starts <= today)
    cols, starts, values = cols[valid], starts[valid], values[valid]
    # 与 TSSUE 一致：公告日或之前最近交易日为分界，前 60 日和公告后相对中证500收益。
    p0, p1, p2 = (np.asarray(close[r, cols], float) for r in (starts-60, starts, today))
    b0, b1, b2 = benchmark[starts-60], benchmark[starts], benchmark[today]
    with np.errstate(divide="ignore", invalid="ignore"):
        before = np.log(p1/p0) - np.log(b1/b0)
        after = np.log(p2/p1) - np.log(b2/b1)
    valid = ((p0>0)&(p1>0)&(p2>0)&(b0>0)&(b1>0)&(b2>0)
             &np.isfinite(before)&np.isfinite(after))
    mom_count = int(valid.sum())
    valid &= np.isfinite(cap[cols]) & (cap[cols]>0) & pd.notna(industry[cols])
    cols, starts, values, before, after = (v[valid] for v in (cols, starts, values, before, after))
    if len(cols) < 10:
        return raw, base_count, mom_count, 0
    # 交易日年龄；披露日非交易日时向前映射，与动量分界一致。
    age = today - starts
    design = np.column_stack((np.ones(len(cols)), before, after))
    # 一次联合 OLS 同时求解全部先衰减版本，与逐版本回归等价。
    weighted = np.column_stack([values] + [decay(values, age, hp, hn) for hp, hn in HALVES.values()])
    residuals = weighted - design @ np.linalg.lstsq(design, weighted, rcond=None)[0]
    residual = residuals[:, 0]
    indices = {pair: i+1 for i, pair in enumerate(HALVES.values())}
    for j, (_, hp, hn, stage) in enumerate(CASES):
        if stage == "none":
            result = decay(values, age, hp, hn)
        elif stage == "before":
            result = residual if np.isinf(hp) and np.isinf(hn) else residuals[:, indices[(hp, hn)]]
        else:
            # 先回归时以残差正负为准，而非原始 AFSUE 的符号。
            result = decay(residual, age, hp, hn)
        raw[j, cols] = result
    return raw, base_count, mom_count, len(cols)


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


def run(root=None, start="2021-10-01", end="2026-09-30", output="afsue_decay_mom_experiment",
        industry_field="industry/industry", market_cap_field="d_essentials/circ_mv"):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_jy_conn, get_zyyx_conn
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(CASES, columns=["version", "half_pos", "half_neg", "decay_stage"]).to_csv(output/"cases.csv", index=False)
    pd.DataFrame([dict(start=start,end=end,industry_field=industry_field,market_cap_field=market_cap_field,
                       variant=1,ridge=.05,min_institutions=3,forecast_days=90,common=True,
                       age_unit="trading_days",momentum_window=60)]).to_csv(output/"settings.csv", index=False)
    records = {n: [] for n in NAMES}; coverage = []
    conn, fin = get_zyyx_conn(), get_jy_conn()
    try:
        with DataPool(ROOT if root is None else root, asset="stock") as data:
            axis = data.axis; dates = np.asarray(axis.trade_dates, dtype="datetime64[D]")
            def field(name):
                arr = data.read(name,end_date=axis.date_count-1,start_date=0,copy=False)
                if arr.shape != (axis.date_count,axis.tick_count):
                    raise ValueError(f"{name}: unexpected shape {arr.shape}")
                return arr
            close, industry, cap = field("d_essentials/close_adj"), field(industry_field), field(market_cap_field)
            # 只用于动量基准；与 TSSUE 一样按交易日向后匹配指数收盘价。
            index = pl.read_database(f"""
                SELECT q.TradingDay day, q.ClosePrice close_price
                FROM QT_IndexQuote q JOIN SecuMain s ON q.InnerCode=s.InnerCode
                WHERE s.SecuCode='000905' AND s.SecuCategory=4
                  AND q.TradingDay<='{pd.Timestamp(end).date()}'
                ORDER BY q.TradingDay
            """, fin, infer_schema_length=None)
            pos = np.searchsorted(index["day"].cast(pl.Date).to_numpy(), dates, side="right") - 1
            benchmark = np.full(len(dates), np.nan); valid = pos >= 0
            benchmark[valid] = index["close_price"].cast(pl.Float64).to_numpy()[pos[valid]]
            params = AFSUEConfig()
            factor = AFSUEFactor(params, localdata=data, connection=conn, financial_connection=fin)
            rows = np.flatnonzero((dates>=np.datetime64(start)) & (dates<=np.datetime64(end)))
            rows = rows[rows+2<len(dates)]
            rows = rows[dates[rows+2]<=np.datetime64(end)]
            if not len(rows): raise ValueError("no dates")
            year = None
            for i in rows:
                day = pd.Timestamp(dates[i]); events = factor.fetch(day, params)
                if day.year != year:
                    year = day.year; print(f"{year}: events={len(events):,}", flush=True)
                ind, mv = np.asarray(industry[i]), np.asarray(cap[i], float)
                raw, nbase, nmom, ncommon = daily_signals(events,axis,dates,i,close,benchmark,ind,mv)
                coverage.append([day,nbase/axis.tick_count,nmom/axis.tick_count,ncommon/axis.tick_count])
                p1,p2 = np.asarray(close[i+1],float),np.asarray(close[i+2],float)
                with np.errstate(divide="ignore",invalid="ignore"):
                    ret=np.where((p1>0)&(p2>0),p2/p1-1,np.nan)
                ret[~np.isfinite(ret)]=np.nan
                for n,v in zip(NAMES,raw):
                    alpha=preprocess(v,ind,mv)
                    g,ls,ic,ric,pic,nic=group_stats(alpha,ret)
                    records[n].append([day,*g,ls,ic,ric,pic,nic,np.isfinite(alpha).mean()])
    finally:
        conn.close(); fin.close(); get_zyyx_conn.cache_clear(); get_jy_conn.cache_clear()
    pd.DataFrame(coverage,columns=["date","base_native","momentum_native","common"]).to_csv(output/"coverage.csv",index=False)
    stats=[]; annual=[]; totals={}; nav={}; long={}; short={}; gcols=[f"G{k}" for k in range(1,11)]
    def ir(s): return s.mean()/s.std() if s.std()>0 else np.nan
    def plot(frame,path,title,ylabel):
        fig,ax=plt.subplots(figsize=(12,6)); frame.plot(ax=ax); ax.set(title=title,ylabel=ylabel)
        fig.tight_layout(); fig.savefig(output/path,dpi=140); plt.close(fig)
    for n,rec in records.items():
        df=pd.DataFrame(rec,columns=["date",*gcols,"LS","IC","RankIC","PosIC","NegIC","coverage"]).set_index("date")
        df.to_csv(output/f"daily_{n}.csv"); totals[n]=df[gcols].sum(min_count=1)
        nav[n]=(1+df.LS).cumprod(); long[n]=(.5*df.G10).cumsum(); short[n]=(-.5*df.G1).cumsum()
        stats.append(dict(version=n,**performance(df.LS),IC=df.IC.mean(),RankIC=df.RankIC.mean(),RankICIR=ir(df.RankIC),
                          PosICIR=ir(df.PosIC),NegICIR=ir(df.NegIC),coverage=df.coverage.mean(),
                          G1=totals[n].G1,G2=totals[n].G2,G9=totals[n].G9,G10=totals[n].G10,
                          monotonicity=totals[n].corr(pd.Series(range(1,11),index=gcols),method="spearman")))
        for y,sub in df.groupby(df.index.year): annual.append(dict(version=n,year=y,**performance(sub.LS)))
        plot(df[gcols].cumsum(),f"groups_{n}.png",f"AFSUE {n}: group excess returns","Cumulative excess return")
    tab=pd.DataFrame(stats).set_index("version")
    if "sharpe" in tab: tab=tab.sort_values("sharpe",ascending=False)
    tab.to_csv(output/"performance.csv"); pd.DataFrame(annual).to_csv(output/"annual_performance.csv",index=False)
    gt=pd.DataFrame(totals); gt.T.to_csv(output/"group_totals.csv")
    for label,names in [("decay",["base",*HALVES]),
                        ("before_mom",["base","mom",*[n+"_mom" for n in HALVES]]),
                        ("after_mom",["base","mom",*["mom_"+n for n in HALVES]])]:
        for key,frame in [("groups",gt),("ls",pd.DataFrame(nav)),("long",pd.DataFrame(long)),("short",pd.DataFrame(short))]:
            plot(frame[names],f"compare_{label}_{key}.png",f"AFSUE {label}: {key}",key)
    print(tab.to_string()); return tab


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root"); p.add_argument("--start",default="2021-10-01"); p.add_argument("--end",default="2026-09-30")
    p.add_argument("--output",default="afsue_decay_mom_experiment")
    p.add_argument("--industry-field",default="industry/industry")
    p.add_argument("--market-cap-field",default="d_essentials/circ_mv")
    a=p.parse_args()
    run(a.root,a.start,a.end,a.output,a.industry_field,a.market_cap_field)
