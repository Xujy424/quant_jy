"""合成数据回归测试；无需 CUDA，不读取或写入真实因子库。"""
import sys
from importlib.util import find_spec
from pathlib import Path
import tempfile
from functools import partial
import numpy as np
import pandas as pd
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from CalcAlpha.baseline.cal_weight import backbone as base
from CalcAlpha.baseline.cal_weight.tree_weight import backbone as tree
from CalcAlpha.baseline.cal_weight.tree_weight import lightgbm_weight as lgbm

def main():
    rng=np.random.default_rng(13)
    T,F,N=24,9,68
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        signal=np.memmap(path/'signal.bin',dtype='f4',mode='w+',shape=(T,F,N))
        signal[:]=rng.standard_normal(signal.shape)
        signal[rng.random(signal.shape)<.13]=np.nan
        signal[:,0,:]=2
        y=(np.nan_to_num(signal[:,1,:])+.5*rng.normal(size=(T,N))).astype('f4')
        y[rng.random(y.shape)<.12]=np.nan
        y[5]=np.nan
        mask=rng.random((T,N))>.1
        mask[15]=False
        dates=pd.bdate_range('2020-01-01',periods=T)
        ticks=np.arange(N).astype(str)
        names=np.arange(F).astype(str)
        windows=list(base.rolling_windows(T,8,4,3,1))
        cache_path=path/'samples'; cache_path.mkdir()
        tree.prepare_shared(cache_path,signal,y,mask,windows,1,.1,(.01,.99),2)
        shared=tree.SharedSamples(cache_path,F)
        for a,b,c,d,ts,te,cache in base.rolling_cache(signal,y,mask,tree.encode_day,8,4,3,1,.1,(.01,.99),compact=True,prepare_workers=2):
            for t in list(range(a,b))+list(range(c,d)):
                if cache[t] is None:
                    assert shared[t] is None
                else:
                    np.testing.assert_array_equal(cache[t][0],shared[t][0])
                    np.testing.assert_array_equal(cache[t][1],shared[t][1])
                    assert not shared[t][0].flags.writeable
            for day_range in (range(a,b),range(c,d)):
                x1,y1,n1,w1=tree.collect_samples(cache,day_range)
                x2,y2,n2,w2=tree.collect_samples(shared,day_range)
                for u,v in zip(x1,x2): np.testing.assert_array_equal(u,v)
                for u,v in [(y1,y2),(n1,n2),(w1,w2)]: np.testing.assert_array_equal(u,v)
        print('PASS shared samples, labels, weights, empty days')
        # Match old per-day testing exactly with nonempty and empty stock pools.
        gain=np.arange(F,dtype=float)
        def predict(x): return np.nan_to_num(x).sum(axis=1)
        old=np.full((T-12,N),np.nan,np.float32)
        used=np.isfinite(gain)&(gain>0)
        for t in range(12,T):
            x,_,eligible=base.process_features(signal[t],mask[t],.1,(.01,.99),compact=True)
            has=np.isfinite(x[used]).any(axis=0)
            if has.any():
                old[t-12,np.flatnonzero(eligible)[has]]=predict(np.ascontiguousarray(x[:,has].T,dtype=np.float32))
        np.testing.assert_array_equal(old,tree.predict_test(predict,gain,signal,mask,12,T,.1,(.01,.99)))
        np.testing.assert_array_equal(np.full_like(old,np.nan),tree.predict_test(predict,np.zeros(F),signal,mask,12,T,.1,(.01,.99)))
        print('PASS batch prediction, no lookahead, empty stocks, no used features')
        # 使用 CPU LightGBM 验证单进程与多进程共用训练链路，不访问真实 GPU 或因子库。
        if find_spec('lightgbm') is None:
            print('SKIP native CPU LightGBM test: lightgbm not installed')
            return
        cfg=dict(objective='regression',device_type='cpu',num_leaves=7,max_bin=15,
                 min_child_samples=5,n_estimators=8,learning_rate=.1,n_jobs=2,
                 random_state=0,verbosity=-1)
        candidates=[cfg,dict(cfg,num_leaves=9)]
        tree.load_data=lambda *a: (dates,ticks,signal,y,mask,names,path)
        tree.save_output=lambda name,dates,ticks,values,data_root,names,importance,records,*a: (values,importance,records)
        fit=partial(lgbm.fit_model,candidates=candidates,refit=True,valid_metric='ccc',early_stopping_rounds=3)
        single=tree.run_tree(fit,None,None,8,4,3,1,.1,(.01,.99),'smoke','ccc',True,path,2)
        multi=tree.run_tree(fit,None,None,8,4,3,1,.1,(.01,.99),'smoke','ccc',True,path,2,(2,3),path)
        np.testing.assert_array_equal(single[0],multi[0])
        assert list(single[1])==list(multi[1])
        for t in single[1]: np.testing.assert_array_equal(single[1][t],multi[1][t])
        assert single[2]==multi[2]
        assert not list(path.glob('tree_samples_*'))
        print('PASS single vs two isolated workers: exact alpha, gain, validation records; temp cleaned')

if __name__=='__main__':
    main()
