import sys, ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dataclasses import dataclass
from types import SimpleNamespace
from time import perf_counter
import numpy as np
import pandas as pd
from GetData import DataPool
from CalcAlpha.smart_money import SmartMoneyFactor, SmartMoneyConfig
class Base:
    def __init__(self,c): self.context=c
s=Path(r"D:/3. projects/xjy/research2workflow/v2/UpdateAlpha/pricevolume/smart_money.py").read_text(encoding="utf-8-sig")
nodes=[n for n in ast.parse(s).body if isinstance(n,ast.ClassDef) and n.name in {"SmartMoneyFactor","SmartMoneyConfig"}]
ns=dict(np=np,pd=pd,dataclass=dataclass,AlphaBase=Base,AlphaMeta=lambda *a,**k:None)
exec(compile(ast.Module(body=nodes,type_ignores=[]),"original","exec"),ns)
with DataPool("Z:/",asset="stock") as pool:
    cfg=SmartMoneyConfig(); old=ns["SmartMoneyFactor"](SimpleNamespace(data=pool,config=cfg)); new=SmartMoneyFactor(cfg,localdata=pool)
    read=pool.read
    stats={}
    def measured_read(*args,**kwargs):
        t=perf_counter(); data=read(*args,**kwargs)
        stats["read"]+=perf_counter()-t
        stats["bytes"]+=data.nbytes
        return data
    pool.read=measured_read
    day="2026-09-30"
    for label,fn in [("current-first",new),("original-warm",old.calculate),("current-warm",new),("original-repeat",old.calculate)]:
        stats={"read":0.,"bytes":0}
        t=perf_counter(); result=fn(day); total=perf_counter()-t
        print(label,"total",round(total,3),"read",round(stats["read"],3),"compute",round(total-stats["read"],3),"read_MB",round(stats["bytes"]/1e6,1),flush=True)
