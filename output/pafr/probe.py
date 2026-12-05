import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import polars as pl
from GetData import DataPool
from CalcAlpha.pafr import PAFRFactor,PAFRConfig
from UpdateData.config import get_jy_conn,get_zyyx_conn
original=pl.read_database
def read(*a,**kw):
 t=time.perf_counter(); print("query start",a[0][:70],flush=True)
 r=original(*a,**kw);print("query done",r.shape,time.perf_counter()-t,flush=True);return r
pl.read_database=read
with DataPool() as pool:
 print("connecting",flush=True)
 c=get_zyyx_conn();print("zyyx ready",flush=True)
 j=get_jy_conn();print("jy ready",flush=True)
 f=PAFRFactor(PAFRConfig(),localdata=pool,connection=c,benchmark_connection=j)
 v=f("2012-01-31")
 import numpy as np
 print("valid",np.isfinite(v).sum(),flush=True)
