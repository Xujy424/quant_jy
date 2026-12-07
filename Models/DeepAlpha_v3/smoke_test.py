"""合成数据验证：准备阶段、缓存只读、四模型训练及输出。"""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from config import Config
from prepare_data import prepare, process_features
from dataset import DataPool, DailyDataset
from main import run


def check(root,device):
    c=Config(); c.data.root=root; c.data.lookback=3
    rng=np.random.default_rng(42); t,n,f=36,10,6
    dates=pd.bdate_range('2020-01-01',periods=t).strftime('%Y-%m-%d').to_numpy(dtype=str)
    np.save(root/'factor_trade_dates.npy',dates)
    np.save(root/'stock_tick.npy',np.array([f'{i:06d}' for i in range(1,n)]+['0']))
    np.save(root/'factor_name.npy',['tick001','snap001','day001','fund001','con001','sjk003'])
    x=rng.normal(size=(t,f,n)).astype('<f4'); x[rng.random(x.shape)<.2]=np.nan
    x[:,:,-1]=np.nan; x[:,:3,0]=np.nan; x[:,3:5,1]=np.nan; x[10,:5,2]=np.nan
    x[9,0,3]=np.inf; x[9,1,3]=9.5
    x.tofile(root/'signal.bin')
    y=rng.normal(0,.02,(t,n)).astype('<f8'); y[-1]=np.nan; y[10,4]=np.nan; y.tofile(root/'vwap_ret.bin')
    industry=np.tile(np.arange(n)%3,(t,1)).astype('<i4'); industry[:,3]=-1; industry[:,-1]=-1
    industry.tofile(root/'industry_aligned.bin')
    c.data.train_end=dates[19]; c.data.valid_end=dates[27]; c.data.test_end=dates[-1]
    state_dir=root/'market_state'; state_dir.mkdir()
    state=rng.normal(size=(t,4)).astype('<f4'); state.tofile(state_dir/'market_state.bin')
    lag=np.vstack([np.zeros((1,4),np.float32),state[:-1]]); lag.tofile(state_dir/'market_state_lag1.bin')
    np.save(state_dir/'market_state_dates.npy',dates); np.save(state_dir/'market_state_names.npy',['a','b','c','d'])
    (state_dir/'metadata.json').write_text(json.dumps({'shape':[t,4],'train_end':c.data.train_end}),encoding='utf-8')
    prepare(c.data)
    pool=DataPool(c.data); np.testing.assert_array_equal(pool.state,lag)
    c.data.state_lag=0; np.testing.assert_array_equal(DataPool(c.data).state,state); c.data.state_lag=1
    assert pool.dims==(4,3,4)
    assert pool.pv[9,3,1]==9.5 and pool.pv[9,3,0]==0
    assert not pool.active[10,2] and pool.active[9,4] and np.isnan(pool.label[9,4])
    assert np.isnan(pool.label[-2:]).all()
    sample=DailyDataset(pool,[9])[0]; ids=sample['ids'].numpy()
    np.testing.assert_allclose(sample['y'].numpy(),y[10,ids],equal_nan=True,rtol=1e-6)
    np.testing.assert_array_equal(sample['x_pv'][3,-1].numpy(),pool.pv[9,3])
    assert torch.isfinite(sample['x_pv']).all() and torch.isfinite(sample['x_fund']).all()
    assert sample['padding'][0].all() and not sample['fund_valid'][1]
    a,b,e=pool.split(); assert pool.dates[a[-1]+2]<=np.datetime64(c.data.train_end)
    assert pool.dates[b[-1]+2]<=np.datetime64(c.data.valid_end)
    assert e[-1]==t-1
    # 验证可选标准化不受缺失值、全空截面、常数因子干扰。
    z,ok=process_features(np.array([[1,2,3,np.nan],[np.nan]*4,[5,5,5,5]],np.float32),zscore=True,clip=5)
    np.testing.assert_allclose(z[:3,0],[-np.sqrt(1.5),0,np.sqrt(1.5)],rtol=1e-6)
    assert np.isfinite(z).all() and (z[:,1:3]==0).all()
    print('PASS: raw values, NaN/Inf, optional zscore, state lags, label shift, purge, node masks',flush=True)
    del pool,sample
    c.model.hidden=16; c.model.layers=1; c.train.epochs=1; c.train.accum=2; c.train.pairs=64
    c.train.device=device; c.train.output=root/'outputs'
    # 原始数据移走，证明训练不依赖原始信号及状态数据。
    (root/'signal.bin').rename(root/'signal.hidden')
    results=run(c,['base','concat','film','moe','moe_static'])
    for r in results:
        assert np.isfinite(r['RankIC']) and r['best_epoch']==1
        alpha=np.load(c.train.output/r['model']/'alpha.npy')
        assert alpha.shape==(len(e),n) and np.isnan(alpha[:,-1]).all()
    print('PASS: five model runs, prepared-only read, alpha output',flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cpu'); a=p.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        check(Path(tmp),a.device)


if __name__=='__main__': main()
