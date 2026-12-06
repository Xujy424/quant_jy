"""AFSUE 联合实验：季度预期 Q0-Q3 × 分母 STD/RIDGE05/RIDGE10/MV/EXPECTED/BREADTH。
保持原 AFSUE 的公告来源、PIT、机构最新预测规则。默认共同样本，另支持原生覆盖。
不改变生产因子、不写 factor_pool。市值单位须通过 --cap-to-yuan 确认。
"""
from pathlib import Path
from datetime import timedelta
import sys
import numpy as np
import pandas as pd
import polars as pl

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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



METHODS = ("q0", "q1", "q2", "q3")
DENOMS = ("std", "ridge05", "ridge10", "mv", "expected", "breadth")
NAMES = [f"{q}_{d}" for q in METHODS for d in DENOMS]


def _datetime(column):
    text = pl.col(column).cast(pl.String)
    return pl.coalesce(text.str.to_datetime("%Y-%m-%d %H:%M:%S%.f", strict=False),
                       text.str.to_datetime("%Y-%m-%d", strict=False)).alias(column)


def prior_inputs(reports):
    """目标公告前一自然日的历史数据：前季累计利润、前三完整自然年季节权重。
    Q1 前期累计为0。历史权重严格复刻原版：12季均为正，否则四等分。
    """
    targets = reports.select("tick", "period", "publish_date").with_row_index("event")
    req = (targets.with_columns(pl.int_ranges(pl.col("period")-16, pl.col("period")).alias("lookup"))
           .explode("lookup").drop("period").rename({"lookup":"period"})
           .with_columns(pl.col("period").cast(pl.Int32),
                         (pl.col("publish_date")-timedelta(days=1)).alias("publish_date")))
    source = reports.select("tick", "period", "publish_date", "profit").sort("publish_date")
    matched = (req.sort("publish_date").join_asof(source, on="publish_date", by=["tick","period"],
                 strategy="backward", check_sortedness=False).sort(["event","period"]))
    cum = matched["profit"].to_numpy().reshape(-1,16)
    periods = reports["period"].to_numpy()
    q = periods % 4
    prior = np.where(q==0, 0., cum[:,-1])
    quarter = np.where(matched["period"].to_numpy().reshape(-1,16)[:,1:] % 4 == 0,
                       cum[:,1:], cum[:,1:]-cum[:,:-1])
    weights = np.full((len(reports),4),.25)
    for k in range(4):
        rows = np.flatnonzero(q==k)
        # 15个单季历史截止目标前一季，向前跳过当年已过的 k 季。
        y = quarter[rows, 15-k-12:15-k].reshape(-1,3,4)
        valid = np.isfinite(y).all(axis=(1,2)) & (y>0).all(axis=(1,2))
        weights[rows[valid]] = (y[valid]/y[valid].sum(axis=2,keepdims=True)).mean(axis=1)
    w = weights[np.arange(len(q)),q]
    remaining = (weights*(np.arange(4)[None,:]>=q[:,None])).sum(axis=1)
    return prior, w, w/remaining


def quarterly_models(periods, prior, w, w_remaining):
    """Fq = slope * FY + intercept，四种季度预期统一为仿射变换。"""
    k = 4-periods%4
    a = np.column_stack([np.full(len(k),.25),w,1./k,w_remaining])
    b = np.column_stack([np.zeros(len(k)),np.zeros(len(k)),-prior/k,-prior*w_remaining])
    return a,b


class Experiment:
    def __init__(self, data, connection, financial_connection, forecast_days, min_institutions, cap, cap_to_yuan):
        self.axis = data.axis
        self.connection = connection
        self.financial_connection = financial_connection
        self.forecast_days = forecast_days
        self.min_institutions = min_institutions
        self.cap = cap
        self.cap_to_yuan = cap_to_yuan
        self._forecasts = {}
        self._year = None

    def load_reports(self, year):
        cutoff = pd.Timestamp(year+1,1,1).date()
        start = pd.Timestamp(year-6,1,1).date()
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
        reports = (pl.read_database(sql, self.financial_connection, infer_schema_length=None)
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
        return reports

    def forecasts(self, year, lower, upper):
        # 同财年预测按所需范围缓存，后续年度仅在区间扩展时重读。
        cached = self._forecasts.get(year)
        if cached is not None and cached[0] <= lower and cached[1] >= upper:
            return cached[2]
        if cached is not None:
            lower, upper = min(lower,cached[0]), max(upper,cached[1])
        sql = f"""
            SELECT id, stock_code tick, organ_id, create_date, entrytime,
                   forecast_np * 10000.0 profit
            FROM rpt_forecast_stk
            WHERE report_year={int(year)} AND report_quarter=4
              AND create_date>='{lower}' AND create_date<'{upper}' AND entrytime<'{upper}'
              AND forecast_np IS NOT NULL AND (reliability>=5 OR reliability IS NULL)
        """
        f = (pl.read_database(sql,self.connection,infer_schema_length=None)
             .with_columns(pl.col("tick").cast(pl.String).str.strip_chars().str.zfill(6),
                           _datetime("create_date"),_datetime("entrytime"),pl.col("profit").cast(pl.Float64))
             .filter(pl.col("profit").is_finite() & pl.col("organ_id").is_not_null()))
        self._forecasts[year] = (lower,upper,f)
        return f

    def build(self, year):
        reports = self.load_reports(year)
        if reports.is_empty():
            return reports.with_columns([pl.lit(None,dtype=pl.Float64).alias(n) for n in NAMES])
        # 实际利润维持原版的公告当日PIT口径；预期输入严格早于公告日。
        actual = quarterly_history(reports,1)[:,-1]
        prior,w,wr = prior_inputs(reports)
        a,b = quarterly_models(reports["period"].to_numpy(),prior,w,wr)
        n = len(reports)
        expected = np.full((n,4),np.nan); std = expected.copy(); anchor = expected.copy(); breadth = expected.copy()
        counts = np.zeros(n,dtype=int)
        t = reports.select("tick","period","publish_date").with_row_index("event")
        t = t.with_columns((pl.col("period")//4).alias("year"),pl.Series("actual",actual))
        t = t.with_columns([pl.Series(f"a{k}",a[:,k]) for k in range(4)]+[pl.Series(f"b{k}",b[:,k]) for k in range(4)])
        for fy in t["year"].unique():
            sub = t.filter(pl.col("year")==fy)
            lower = sub["publish_date"].min()-timedelta(days=self.forecast_days)
            upper = sub["publish_date"].max()
            f = self.forecasts(fy,lower,upper)
            # 逐事件PIT筛选，之后每机构只保留最新预测。
            f = (sub.join(f,on="tick",how="inner")
                 .filter((pl.col("create_date")<pl.col("publish_date").cast(pl.Datetime)) &
                         (pl.col("entrytime")<pl.col("publish_date").cast(pl.Datetime)) &
                         (pl.col("create_date")>=(pl.col("publish_date")-timedelta(days=self.forecast_days)).cast(pl.Datetime)))
                 .sort(["event","organ_id","create_date","entrytime","id"])
                 .unique(["event","organ_id"],keep="last"))
            if f.is_empty():
                continue
            f = f.with_columns([(pl.col("profit")*pl.col(f"a{k}")+pl.col(f"b{k}")).alias(f"q{k}") for k in range(4)])
            agg = [pl.len().alias("count")]
            for k in range(4):
                x=pl.col(f"q{k}")
                agg.extend([x.mean().alias(f"mean{k}"),x.std(ddof=1).alias(f"std{k}"),
                            x.abs().median().alias(f"anchor{k}"),
                            (pl.col("actual")-x).sign().mean().alias(f"breadth{k}")])
            g=f.group_by("event").agg(agg)
            idx=g["event"].to_numpy(); counts[idx]=g["count"].to_numpy()
            g=g.filter(pl.col("count")>=self.min_institutions); idx=g["event"].to_numpy()
            for k in range(4):
                expected[idx,k]=g[f"mean{k}"].to_numpy(); std[idx,k]=g[f"std{k}"].to_numpy()
                anchor[idx,k]=g[f"anchor{k}"].to_numpy(); breadth[idx,k]=g[f"breadth{k}"].to_numpy()
        # 严格使用公告日前最近交易日的市值；市值单位显式转换为元。
        dates=np.asarray(self.axis.trade_dates,dtype="datetime64[D]")
        rows=np.searchsorted(dates,reports["publish_date"].to_numpy().astype("datetime64[D]"),side="left")-1
        cols=np.array([self.axis._tick_positions.get(t,-1) for t in reports["tick"]],dtype=np.intp)
        mv=np.full(n,np.nan); ok=(rows>=0)&(cols>=0)
        mv[ok]=np.asarray(self.cap[rows[ok],cols[ok]],float)*self.cap_to_yuan
        values={}
        for k,q in enumerate(METHODS):
            error=actual-expected[:,k]
            ds=(std[:,k],np.hypot(std[:,k],.05*anchor[:,k]),np.hypot(std[:,k],.10*anchor[:,k]),mv,np.abs(expected[:,k]))
            for d,scale in zip(DENOMS[:-1],ds):
                v=np.full(n,np.nan); valid=np.isfinite(error)&np.isfinite(scale)&(scale>0)
                v[valid]=error[valid]/scale[valid]; v[~np.isfinite(v)]=np.nan
                values[f"{q}_{d}"]=v
            values[f"{q}_breadth"]=np.where(np.isfinite(error),breadth[:,k],np.nan)
        result=reports.select("tick","period","priority","publish_date","id").with_columns(
            [pl.Series(k,v) for k,v in values.items()]+[pl.Series("actual",actual),pl.Series("n_institutions",counts)]+
            [pl.Series(f"expected_{q}",expected[:,k]) for k,q in enumerate(METHODS)])
        return result

    def fetch(self, day):
        if self._year!=day.year:
            self.events=self.build(day.year); self._year=day.year
        return latest_events(self.events,day)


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




def forecast_diagnostics(events, start, end, year, common=True):
    """每个股票报告期首次披露（不按有效性选事件），避免重复公告加权。"""
    x=(events.sort(["tick","period","publish_date","priority","id"])
       .unique(["tick","period"],keep="first")
       .filter((pl.col("publish_date").dt.year()==year)&
               (pl.col("publish_date")>=pd.Timestamp(start).date())&
               (pl.col("publish_date")<=pd.Timestamp(end).date())))
    if x.is_empty(): return []
    act=x["actual"].to_numpy(); qtr=x["period"].to_numpy()%4+1
    pred=np.column_stack([x[f"expected_{q}"].to_numpy() for q in METHODS])
    common_mask=np.isfinite(act)&np.isfinite(pred).all(axis=1)
    out=[]
    for k,q in enumerate(METHODS):
        for quarter in [0,1,2,3,4]:
            valid=(common_mask if common else (np.isfinite(act)&np.isfinite(pred[:,k]))) & ((qtr==quarter) if quarter else True)
            y=act[valid]; p=pred[valid,k]; e=y-p
            out.append(dict(year=year,model=q,quarter=quarter,n=len(y),abs_error_sum=np.abs(e).sum(),
                            abs_actual_sum=np.abs(y).sum(),error_sum=e.sum(),
                            MAE=np.abs(e).mean() if len(y) else np.nan,
                            WAPE=np.abs(e).sum()/np.abs(y).sum() if np.abs(y).sum()>0 else np.nan))
    return out


def run(root=None,start="2021-10-01",end="2026-09-30",output="afsue_experiment",forecast_days=90,min_institutions=3,
        cap_to_yuan=1.,common=True,industry_field="industry/industry",market_cap_field="basic/market_cap"):
    from GetData import DataPool
    from UpdateData.config import ROOT,get_jy_conn,get_zyyx_conn
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([(q,d,f"{q}_{d}") for q in METHODS for d in DENOMS],columns=["quarter_model","denominator","version"]).to_csv(output/"cases.csv",index=False)
    pd.DataFrame([dict(start=start,end=end,forecast_days=forecast_days,min_institutions=min_institutions,cap_to_yuan=cap_to_yuan,common=common,industry_field=industry_field,market_cap_field=market_cap_field)]).to_csv(output/"settings.csv",index=False)
    conn,fin=get_zyyx_conn(),get_jy_conn(); records={n:[] for n in NAMES}; diag=[]; native=[]
    try:
        with DataPool(ROOT if root is None else root,asset="stock") as data:
            axis=data.axis; dates=np.asarray(axis.trade_dates,dtype="datetime64[D]")
            def field(name):
                arr=data.read(name,end_date=axis.date_count-1,start_date=0,copy=False)
                if arr.shape!=(axis.date_count,axis.tick_count): raise ValueError(f"{name}: unexpected shape {arr.shape}")
                return arr
            close,industry,cap=field("d_essentials/close_adj"),field(industry_field),field(market_cap_field)
            exp=Experiment(data,conn,fin,forecast_days,min_institutions,cap,cap_to_yuan)
            rows=np.flatnonzero((dates>=np.datetime64(start))&(dates<=np.datetime64(end)))
            rows=rows[(rows+2<len(dates))&(dates[np.minimum(rows+2,len(dates)-1)]<=np.datetime64(end))]
            if not len(rows): raise ValueError("no dates")
            prev=None
            for i in rows:
                day=pd.Timestamp(dates[i]); e=exp.fetch(day)
                if prev!=day.year:
                    if not exp.events.is_empty(): diag.extend(forecast_diagnostics(exp.events,start,end,day.year,common))
                    print(f"{day.year}: events={len(exp.events):,}",flush=True); prev=day.year
                raw=np.array([align(axis,e,e[n].to_numpy()) for n in NAMES],dtype=float)
                native.append([day,*np.isfinite(raw).mean(axis=1)])
                if common: raw[:,~np.isfinite(raw).all(axis=0)]=np.nan
                p1,p2=np.asarray(close[i+1],float),np.asarray(close[i+2],float)
                with np.errstate(divide="ignore",invalid="ignore"):
                    ret=np.where((p1>0)&(p2>0),p2/p1-1,np.nan)
                ret[~np.isfinite(ret)]=np.nan
                for n,v in zip(NAMES,raw):
                    alpha=preprocess(v,np.asarray(industry[i]),np.asarray(cap[i],float))
                    g,ls,ic,ric,pic,nic=group_stats(alpha,ret)
                    records[n].append([day,*g,ls,ic,ric,pic,nic,np.isfinite(alpha).mean()])
    finally:
        conn.close(); fin.close(); get_zyyx_conn.cache_clear(); get_jy_conn.cache_clear()
    pd.DataFrame(native,columns=["date",*NAMES]).to_csv(output/"native_coverage.csv",index=False)
    d=pd.DataFrame(diag); d.to_csv(output/"forecast_errors_annual.csv",index=False)
    if not d.empty:
        s=d.groupby(["model","quarter"])[["n","abs_error_sum","abs_actual_sum","error_sum"]].sum()
        s["MAE"]=s.abs_error_sum/s.n.replace(0,np.nan); s["WAPE"]=s.abs_error_sum/s.abs_actual_sum.replace(0,np.nan); s["bias"]=s.error_sum/s.n.replace(0,np.nan)
        s.to_csv(output/"forecast_errors.csv")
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
    tab=pd.DataFrame(stats).set_index("version"); tab=tab.sort_values("sharpe",ascending=False) if "sharpe" in tab else tab
    tab.to_csv(output/"performance.csv"); pd.DataFrame(annual).to_csv(output/"annual_performance.csv",index=False)
    gt=pd.DataFrame(totals); gt.T.to_csv(output/"group_totals.csv")
    for q in METHODS:
        names=[f"{q}_{d}" for d in DENOMS]
        for label,frame in [("groups",gt),("ls",pd.DataFrame(nav)),("long",pd.DataFrame(long)),("short",pd.DataFrame(short))]:
            plot(frame[names],f"compare_{q}_{label}.png",f"AFSUE {q}: {label}",label)
    for denom in DENOMS:
        names=[f"{q}_{denom}" for q in METHODS]
        plot(gt[names],f"compare_{denom}_groups.png",f"Quarter models: {denom}","Cumulative excess return")
        plot(pd.DataFrame(nav)[names],f"compare_{denom}_ls.png",f"Quarter models: {denom}","NAV")
    print(tab.to_string()); return tab


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root"); p.add_argument("--start",default="2021-10-01"); p.add_argument("--end",default="2026-09-30")
    p.add_argument("--output",default="afsue_experiment"); p.add_argument("--forecast-days",type=int,default=90)
    p.add_argument("--min-institutions",type=int,default=3);
    p.add_argument("--cap-to-yuan", type=float, default=1.0)
    p.add_argument("--native-coverage",action="store_true"); p.add_argument("--industry-field",default="industry/industry")
    p.add_argument("--market-cap-field",default="d_essentials/circ_mv")
    a=p.parse_args()
    if a.forecast_days<1 or a.min_institutions<2 or not np.isfinite(a.cap_to_yuan) or a.cap_to_yuan<=0: p.error("invalid parameters")
    run(a.root,a.start,a.end,a.output,a.forecast_days,a.min_institutions,a.cap_to_yuan,not a.native_coverage,a.industry_field,a.market_cap_field)
