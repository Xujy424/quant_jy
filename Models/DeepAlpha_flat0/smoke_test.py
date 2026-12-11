"""小型合成数据端到端测试；无需原始真实数据或GPU。"""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
import pandas as pd
import torch
from config import Config
from data import prepare
from dataset import PanelDataset, PanelLoader
from models import input_spec, build_model
from main import run as fixed
from main_rolling import run as rolling, rolling_splits
from trainer import valid_loss
from losses import loss_fn


def test(root):
    rng = np.random.default_rng(42)
    t, n, f = 70, 12, 6
    md = pd.bdate_range('2018-01-01', periods=350+t).to_numpy(dtype='datetime64[D]')
    dates = md[-t:]
    ticks = np.array([f'{i:06d}' for i in range(1, n)] + ['0'])
    np.save(root/'factor_trade_dates.npy', dates)
    np.save(root/'stock_tick.npy', ticks)
    np.save(root/'factor_name.npy', ['tick1', 'snap1', 'day1', 'fund1', 'con1', 'sjk003'])
    raw = rng.normal(size=(t, f, n)).astype('<f4')
    raw[rng.random(raw.shape) < .1] = np.nan
    raw[:, :3, 0] = np.nan  # 某股票无量价历史，但基本面仍有效
    raw[:, 3:5, 1] = np.nan
    raw[10, :, 2] = np.nan
    raw[10, 0, 3] = np.inf
    raw.tofile(root/'signal.bin')
    y = rng.normal(0, .02, (t, n)).astype('<f8')
    y[11, 2] = np.nan
    y[12] = .02  # 常数截面
    y[13] = np.nan
    y.tofile(root/'vwap_ret.bin')
    (y*2).tofile(root/'vwap_ret_5.bin')
    ind = np.tile(np.arange(n, dtype='<i4') % 3, (t, 1))
    ind[:, 3] = -1
    ind.tofile(root/'industry_aligned.bin')
    np.save(root/'monitor_dates.npy', md)
    with ZipFile(root/'monitor.zip', 'w') as z:
        for group, fields in prepare.STATE_FIELDS.items():
            for name in fields:
                z.writestr(f'monitor/{group}/{name}.bin', rng.normal(size=len(md)).astype('<f4').tobytes())
        z.writestr('monitor/style/index_level.bin', (100*np.exp(rng.normal(0,.01,len(md)).cumsum())).astype('<f4').tobytes())
    for key in ('DATES_FILE','TICKS_FILE','NAMES_FILE','SIGNAL_FILE','VWAP1_FILE','VWAP5_FILE','INDUSTRY_FILE','MONITOR_ZIP','MONITOR_DATES','OUTPUT'):
        setattr(prepare, key, root / getattr(prepare,key).name)
    prepare.STATE_TRAIN_END = str(dates[18])
    prepare.main()
    c = Config(data_dir=prepare.OUTPUT, output=root/'outputs', models=('base','concat','film','moe','moe_static','gru_base','gru_state'),
               horizon=5, lookback=4, train_end=str(dates[31]), valid_end=str(dates[47]), test_end=str(dates[-1]),
               rolling_first_test=str(dates[40]), train_days=24, valid_days=12, test_days=11,
               hidden=8, heads=2, layers=2, epochs=2, patience=2, accum=3, pairs=64,
               device='cpu', amp=False, block_size=5, prefetch=True)
    # 两种期限：原始远期收益只平移、截面标准化；最后h+1行缺失。
    for h, r in ((1,y),(5,y*2)):
        a = np.load(c.data_dir/f'label_{h}d.npy')
        assert np.isnan(a[-h-1:]).all() and np.isnan(a[12]).all()
        np.testing.assert_allclose(a[11], 0)
        for i in (0, 10, 20):
            v = r[i+1,:-1]
            np.testing.assert_allclose(a[i], (v-np.nanmean(v))/np.nanstd(v), atol=1e-6, equal_nan=True)
    state = np.load(c.data_dir/'state.npy')
    assert state.shape == (t,29) and np.isfinite(state).all()
    # CPU逐日与同一分块算法（在CPU模拟缓存）的逐值一致性。
    for name in c.models:
        d = PanelDataset(c.data_dir, c.horizon, **input_spec(name,c.lookback))
        tr, va, te = d.split(0,32,48,t)
        assert tr[-1]+d.offset < 32 and va[-1]+d.offset < 48 and te[-1]==t-1
        assert d.active[10, 2] == False and d.active[12, 0]
        day = d.sample(10)
        if not name.startswith('gru'):
            assert day['x']['padding'][0].all()
        seq = PanelLoader(d, np.arange(9,17), c, 'cpu')
        block = PanelLoader(d, np.arange(9,17), c, 'cpu')
        block.cache = True  # 不调用CUDA，测试相同分块切片/gather逻辑
        for a,b in zip(seq,block,strict=True):
            assert a['date_idx']==b['date_idx']
            torch.testing.assert_close(a['y'],b['y'],equal_nan=True)
            torch.testing.assert_close(a['ids'],b['ids'])
            for k in a['x']:
                if k=='industry':
                    for u,v in zip(a['x'][k],b['x'][k],strict=True):
                        torch.testing.assert_close(u,v)
                else:
                    torch.testing.assert_close(a['x'][k],b['x'][k])
        assert d.dims['pv']==4 and d.dims['fund']==3
        assert ('state' in d.features) == (name in ('concat','film','moe','gru_state'))
        model = build_model(name,d.dims,c).eval()
        assert torch.isfinite(model(day['x'])).all()
    d = PanelDataset(c.data_dir,c.horizon,**input_spec('base',c.lookback))
    pair = replace(c,loss='pairwise')
    val = PanelLoader(d,np.arange(16,20),pair,'cpu')
    model = build_model('base',d.dims,pair)
    assert valid_loss(model,val,pair,torch.device('cpu')) == valid_loss(model,val,pair,torch.device('cpu'))
    assert loss_fn(torch.zeros(3),torch.ones(3),pair) is None
    # 训练只读prepared，原始数据移走仍可运行。
    (root/'signal.bin').rename(root/'signal.hidden')
    fixed(c)
    for name in c.models:
        p = c.output/'fixed'/name
        log = pd.read_csv(p/'train_log.csv'); met = pd.read_csv(p/'metrics.csv').iloc[0]
        assert met.best_epoch == log.valid_loss.idxmin()+1
        assert np.isclose(met.valid_loss_best,log.valid_loss.min())
        a = np.load(p/'alpha.npy'); assert a.shape==(22,n) and np.isnan(a[:,-1]).all()
    # 真实rolling入口，核验下一窗口确实收到上一个最佳checkpoint。
    import main_rolling as mr
    import trainer
    from unittest.mock import patch
    original = mr.run_window
    original_valid = trainer.valid_loss
    calls = 0

    def forced_nonlast_best(model, loader, cfg, device):
        # 人为让第二轮验证损失更高，专门验证恢复的是最佳而非最后一轮。
        nonlocal calls
        calls += 1
        return original_valid(model, loader, cfg, device) + (100 if calls % 2 == 0 else 0)
    last = None
    def checked(model,data,splits,cfg,out,device):
        nonlocal last
        if last is not None:
            prev = torch.load(last,map_location='cpu',weights_only=True)
            for k,v in model.state_dict().items(): torch.testing.assert_close(v,prev[k])
        best,pred=original(model,data,splits,cfg,out,device)
        last=out/'best_model.pt'
        state=torch.load(last,map_location='cpu',weights_only=True)
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,state[k])
        return best,pred
    mr.run_window=checked
    try:
        with patch('trainer.valid_loss', forced_nonlast_best):
            rolling(replace(c,models=('gru_state',)))
    finally:
        mr.run_window=original
    p=c.output/'rolling'/'gru_state'
    np.testing.assert_array_equal(np.load(p/'alpha_dates.npy'),dates[40:])
    assert np.load(p/'alpha.npy').shape==(30,n)
    windows=pd.read_csv(p/'windows.csv'); assert windows.test_days.tolist()==[11,11,8] and windows.best_epoch.tolist()==[1,1,1]
    for s in rolling_splits(d,c):
        tr,va,te=s; assert tr[-1]+d.offset<va[0] and va[-1]+d.offset<te[0]
    for i in range(1,4):
        l=pd.read_csv(p/'windows'/f'{i:03d}'/'train_log.csv')
        assert int(windows.iloc[i-1].best_epoch)==l.valid_loss.idxmin()+1
    print('PASS: preprocessing, label alignment/Z-score, 7 models, block equality, fixed fit, rolling warm-start & OOS stitching')


if __name__=='__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        test(Path(tmp))
