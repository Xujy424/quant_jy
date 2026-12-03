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
    for day in ["2013-01-07","2026-09-30"]:
        values=[]
        for label,fn in [("original",old.calculate),("blocked",new)]:
            t=perf_counter(); result=fn(day)
            print(day,label,round(perf_counter()-t,3),"seconds; finite",np.isfinite(result).sum(),flush=True)
            values.append(result)
        np.testing.assert_array_equal(values[0],values[1],strict=True)
        print("EXACT PARITY",day,flush=True)
