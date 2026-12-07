"""截面 Pearson IC、Spearman RankIC。"""
import numpy as np
import pandas as pd

def metrics(pred,target):
    m=np.isfinite(pred)&np.isfinite(target); x,y=pred[m],target[m]
    if len(x)<3 or np.std(x)==0 or np.std(y)==0: return np.nan,np.nan
    ic=np.corrcoef(x,y)[0,1]
    rankic=np.corrcoef(pd.Series(x).rank().to_numpy(),pd.Series(y).rank().to_numpy())[0,1]
    return float(ic),float(rankic)


