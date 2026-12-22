"""合成数据回归测试；无需 CUDA，不读取或写入真实因子库。"""
import sys
from importlib.util import find_spec
from pathlib import Path
import tempfile
from functools import partial
from itertools import chain
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from CalcAlpha.baseline.cal_weight import backbone as base
from CalcAlpha.baseline.cal_weight.tree_weight import backbone as tree
from CalcAlpha.baseline.cal_weight.tree_weight import lightgbm_weight as lgbm

def check_bin_cache(signal, y, mask, shared, windows):
    """模拟 Dataset 行编码接口；验证因果锚点、标签、权重、分组次数。"""
    created, subsets, refits = [], [], []

    class Dataset:
        def __init__(self, x, label=None, weight=None, reference=None, params=None, **kwargs):
            self.x = np.concatenate(x) if isinstance(x, list) else x
            self.label, self.weight, self.reference, self.params = label, weight, reference, params
            if x is not None:
                created.append(self)

        def construct(self):
            return self

        def get_params(self):
            return {'max_bin': self.params['max_bin']}

        def subset(self, indices, params):
            ds = object.__new__(Dataset)
            ds.x, ds.label = self.x[indices], self.label[indices]
            ds.reference, ds.params = self, params
            subsets.append(ds)
            return ds

        def set_label(self, y):
            self.label = y.copy()
            return self

        def set_weight(self, weight):
            self.weight = weight.copy()
            return self

    class Booster:
        def free_dataset(self): pass
        def feature_importance(self, **kwargs): return np.ones(signal.shape[1])
        def predict(self, x, **kwargs): return np.nan_to_num(x).sum(axis=1)

    def train(cfg, ds, **kwargs):
        refits.append(ds)
        return Booster()

    def fit_candidates(items, *args):
        i, candidate, cfg, rounds = items[0]
        return .2, -i, candidate, cfg, rounds, dict(ccc=.2, ic=.3, pred_std=.4), None

    def check(cache_iter):
        state = {}
        created.clear(); subsets.clear(); refits.clear()
        for i, (a,b,c,d,ts,te,cache) in enumerate(cache_iter):
            prior = len(created)
            result = lgbm.fit_model(cache,a,b,c,d,
                       [dict(n_estimators=3, max_bin=15, n_jobs=2)],
                       True, 'ccc', None, bin_cache_windows=3, test_days=3, bin_state=state)
            if i % 3 == 0:
                assert len(created)-prior == 2
                tr = tree.collect_samples(cache,range(a,b))
                np.testing.assert_array_equal(created[-2].x,np.concatenate(tr[0]))
                assert created[-1].reference is created[-2]
                assert not np.any(created[-1].label)
            else:
                assert len(created) == prior
            for ds, days in zip(subsets[-3:], (range(a,b),range(c,d),chain(range(a,b),range(c,d)))):
                xs, yy, _, ww = tree.collect_samples(shared,days)
                np.testing.assert_array_equal(ds.x,np.concatenate(xs))
                np.testing.assert_array_equal(ds.label,yy)
                np.testing.assert_array_equal(ds.weight,ww)
            assert refits[-1] is subsets[-1]
            assert result[2]['bin_anchor'] == (a//9)*9
        assert len(created) == 2*((len(windows)+2)//3)
        assert len(subsets) == 3*len(windows)

    with patch.dict(sys.modules, {'lightgbm': SimpleNamespace(Dataset=Dataset, train=train)}), \
            patch.object(lgbm, 'fit_candidates', fit_candidates):
        check(base.rolling_cache(signal,y,mask,tree.encode_day,8,4,3,1,.1,(.01,.99),
                                 compact=True,prepare_workers=2,window_batch=3))
        check((*w,shared) for w in windows)
    print('PASS mock bin cache: anchor-only reference, grouped/raw/mmap, train/valid/refit rows and weights')


def check_native_bins(signal, y, mask, cfg):
    """实际 LightGBM：同一分箱规则下，缓存子集与直接编码预测对照。"""
    import lightgbm as lgb

    params, rounds = lgbm.model_config(cfg)
    for i, (a,b,c,d,ts,te,cache) in enumerate(base.rolling_cache(
            signal,y,mask,tree.encode_day,8,4,3,1,.1,(.01,.99),
            compact=True,prepare_workers=2,window_batch=2)):
        train = tree.collect_samples(cache,range(a,b))
        if i%2 == 0:
            bins = lgbm.BinCache(cache,a,b,c,d,3,2,train,params)
            reference = lgbm.build_dataset(train,params)
        for days in (range(a,b),chain(range(a,b),range(c,d))):
            days = tuple(days)
            samples = tree.collect_samples(cache,days)
            cached = bins.subset(days,samples,params)
            direct = lgbm.build_dataset(samples,params,reference=reference)
            np.testing.assert_array_equal(cached.get_label(),direct.get_label())
            np.testing.assert_allclose(cached.get_weight(),direct.get_weight(),rtol=1e-7,atol=1e-7)
            x = np.concatenate(samples[0])
            m1 = lgb.train(params,cached,num_boost_round=rounds)
            m2 = lgb.train(params,direct,num_boost_round=rounds)
            np.testing.assert_allclose(m1.predict(x),m2.predict(x),rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose(m1.feature_importance(importance_type='gain'),
                                       m2.feature_importance(importance_type='gain'),rtol=1e-5,atol=1e-6)
    print('PASS native binned subset vs direct encoding (same reference), label/weight/prediction/gain')

def main():
    rng=np.random.default_rng(13)
    T,F,N=35,9,68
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
        check_bin_cache(signal,y,mask,shared,windows)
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
        cfg=dict(objective='regression',device_type='cuda' if '--cuda' in sys.argv else 'cpu',num_leaves=7,max_bin=15,
                 min_child_samples=5,n_estimators=8,learning_rate=.1,n_jobs=2,
                 random_state=0,verbosity=-1)
        check_native_bins(signal,y,mask,cfg)
        if '--cuda' in sys.argv:
            return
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
        fit=partial(lgbm.fit_model,candidates=candidates,refit=True,valid_metric='ccc',
                    early_stopping_rounds=3,bin_cache_windows=2,test_days=3,bin_state={})
        single=tree.run_tree(fit,None,None,8,4,3,1,.1,(.01,.99),'smoke','ccc',True,path,2,window_batch=2)
        # 重新初始化状态，跨进程只传未构造 Dataset 的配置。
        fit=partial(fit,bin_state={})
        multi=tree.run_tree(fit,None,None,8,4,3,1,.1,(.01,.99),'smoke','ccc',True,path,2,(2,3),path,2)
        np.testing.assert_array_equal(single[0],multi[0])
        for t in single[1]: np.testing.assert_array_equal(single[1][t],multi[1][t])
        assert single[2]==multi[2]
        assert not list(path.glob('tree_samples_*'))
        print('PASS cached single vs two isolated workers: same group anchors and outputs')

if __name__=='__main__':
    main()
