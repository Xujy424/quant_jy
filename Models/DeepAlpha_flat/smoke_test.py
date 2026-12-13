"""小型合成数据端到端测试；无需原始真实数据或GPU。"""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
from config import Config, FixedSplit, RollingSplit
from data import prepare
from Models.info.panel_dataset import PanelDataset
from Models.info.panel_dataloader import PanelLoader
from models import input_spec, build_model
from main import run, make_splits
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
    # Local日期更长、股票乱序，并有预留空位；行业使用原始float32。
    order = np.arange(n)[::-1]
    local_ticks = ticks[order]
    np.save(root/'dates.npy', md)
    np.save(root/'stock_ticks.npy', local_ticks)
    ind = np.tile(np.arange(n, dtype='<f4') % 3, (len(md), 1))
    ind[:, 3] = np.nan
    ind[:, order].tofile(root/'industry.bin')
    monitor = root/'monitor'
    for group, fields in prepare.STATE_FIELDS.items():
        (monitor/group).mkdir(parents=True, exist_ok=True)
        for name in fields:
            rng.normal(size=len(md)).astype('<f4').tofile(monitor/group/f'{name}.bin')
    (100*np.exp(rng.normal(0,.01,len(md)).cumsum())).astype('<f4').tofile(monitor/'style/index_level.bin')
    for key in ('DATES_FILE','TICKS_FILE','NAMES_FILE','SIGNAL_FILE','VWAP1_FILE','VWAP5_FILE','INDUSTRY_FILE','LOCAL_DATES','LOCAL_TICKS','MONITOR_ROOT','OUTPUT'):
        setattr(prepare, key, root / getattr(prepare,key).name)
    prepare.STATE_TRAIN_END = str(dates[18])
    # Factor 尾部日期及中间/末尾股票占位；占位数据故意非空，确认不参与统计。
    padded_dates = np.r_[dates, np.full(3, np.datetime64('NaT', 'D'))]
    padded_ticks = np.insert(ticks, 3, '000000')
    src_cols = np.delete(np.arange(n + 1), 3)
    padded_raw = np.full((t+3, f, n+1), 123., dtype='<f4')
    padded_raw[:t, :, src_cols] = raw
    padded_raw.tofile(root/'signal.bin')
    np.save(root/'factor_trade_dates.npy', padded_dates)
    np.save(root/'stock_tick.npy', padded_ticks)
    for h, r in ((1, y), (5, y*2)):
        padded_y = np.full((t+3, n+1), .99, dtype='<f8')
        padded_y[:t, src_cols] = r
        padded_y.tofile(root/('vwap_ret.bin' if h == 1 else 'vwap_ret_5.bin'))
    prepare.main()
    np.testing.assert_array_equal(np.load(prepare.OUTPUT/'dates.npy'), dates)
    np.testing.assert_array_equal(np.load(prepare.OUTPUT/'ticks.npy'), ticks[:-1])
    np.testing.assert_array_equal(np.load(prepare.OUTPUT/'stock_ids.npy'), np.arange(n-1))
    for name, cols in {'pv': np.arange(3), 'fund': np.arange(3,5)}.items():
        expected = [prepare.process_features(raw[i,cols,:-1]) for i in range(t)]
        np.testing.assert_array_equal(np.load(prepare.OUTPUT/f'{name}.npy'), np.stack([v[0] for v in expected]))
        np.testing.assert_array_equal(np.load(prepare.OUTPUT/f'{name}_valid.npy'), np.stack([v[1] for v in expected]))
    c = Config(data_dir=prepare.OUTPUT, output=root/'outputs', models=('base','concat','film','moe','moe_static','gru_base','gru_state'),
               horizon=5, lookback=4, split=FixedSplit(train_end=str(dates[31]), valid_end=str(dates[47]), test_end=str(dates[-1])),
               hidden=8, heads=2, layers=2, epochs=2, patience=2, accum=3,
               device='cpu', amp=False, block_size=5, prefetch=True)
    # 两种期限：原始远期收益只平移、截面标准化；最后h+1行缺失。
    for h, r in ((1,y),(5,y*2)):
        a = np.load(c.data_dir/f'label_{h}d.npy')
        assert np.isnan(a[-h-1:]).all() and np.isnan(a[12]).all()
        assert np.isnan(a[11]).all()
        for i in (0, 10, 20):
            v = r[i+1,:-1].copy()
            v[~np.load(c.data_dir/'active.npy')[i]] = np.nan
            np.testing.assert_allclose(a[i], (v-np.nanmean(v))/np.nanstd(v), atol=1e-6, equal_nan=True)
    state = np.load(c.data_dir/'state.npy')
    assert state.shape == (t,29) and np.isfinite(state).all()
    # T日状态用T日原值及此前252日统计量，排除额外滞后。
    key = 'moneyflow/active_buy_ratio'
    x = pd.Series(np.fromfile(monitor/f'{key}.bin', dtype='<f4'))
    hist = x.shift(1).rolling(252, min_periods=60)
    expected = ((x-hist.mean())/hist.std(ddof=0)).clip(-5,5).iloc[-t:].to_numpy(np.float32)
    np.testing.assert_allclose(state[:,0], expected, atol=1e-6)

    # CPU逐日与同一分块算法（在CPU模拟缓存）的逐值一致性。
    for name in c.models:
        d = PanelDataset(c.data_dir, c.horizon, **input_spec(name,c.lookback))
        tr, va, te = d.split(0,32,48,t)
        assert tr[-1]+d.offset < 32 and va[-1]+d.offset < 48 and te[-1]==t-1
        assert d.active[10, 2] == False and d.active[12, 0]
        day = next(iter(PanelLoader(d, [10], c, 'cpu')))
        if not name.startswith('gru'):
            assert not day['x']['pv_valid'][0].any()
        seq = PanelLoader(d, np.arange(9,17), c, 'cpu')
        block = PanelLoader(d, np.arange(9,17), c, 'cpu')
        block.cache = True  # 不调用CUDA，测试相同分块切片/gather逻辑
        for a,b in zip(seq,block,strict=True):
            assert a['date_idx']==b['date_idx']
            torch.testing.assert_close(a['y'],b['y'],equal_nan=True)
            torch.testing.assert_close(a['ids'],b['ids'])
            for k in a['x']:
                if isinstance(a['x'][k], tuple):
                    for u,v in zip(a['x'][k],b['x'][k],strict=True):
                        torch.testing.assert_close(u,v)
                else:
                    torch.testing.assert_close(a['x'][k],b['x'][k])
        # 随机非连续日期，使用原始 mmap 独立验证索引结果。
        shuffled = PanelLoader(d, [14, 9, 16, 10, 12, 11], c, 'cpu', shuffle=True)
        shuffled.cache = True
        for batch in shuffled:
            t0 = batch['date_idx']
            ix = np.flatnonzero(d.active[t0])
            np.testing.assert_array_equal(batch['ids'], d.stock_ids[ix])
            np.testing.assert_array_equal(batch['y'], d.label[t0, ix])
            for key, (arr, scope, window) in d.dense.items():
                expected = arr[t0-window+1:t0+1]
                if scope == 'stock':
                    expected = expected[:, ix].swapaxes(0, 1)
                    if window == 1:
                        expected = expected[:, 0]
                elif window == 1:
                    expected = expected[0]
                np.testing.assert_array_equal(batch['x'][key], expected)
            for key, (nodes, gp, dp) in d.groups.items():
                expected = [nodes[gp[i]:gp[i+1]] for i in range(dp[t0], dp[t0+1])]
                for actual, ref in zip(batch['x'][key], expected, strict=True):
                    np.testing.assert_array_equal(actual, ref)
        hybrid = not name.startswith('gru')
        assert ('industry_fund_groups' in d.groups) == hybrid
        assert 'industry' not in d.dense
        if hybrid:
            # 所有日期的预计算分组必须与原实时分组逐组完全一致。
            ind_cache = np.load(c.data_dir/'industry.npy')
            fund_mask = np.load(c.data_dir/'fund_valid.npy')
            pv_mask = np.load(c.data_dir/'pv_valid.npy')
            for batch in PanelLoader(d, np.arange(c.lookback-1, t), c, 'cpu'):
                t0 = batch['date_idx']
                ids = np.flatnonzero(d.active[t0])
                x0 = batch['x']
                codes = ind_cache[t0, ids]
                valid = (codes >= 0) & fund_mask[t0, ids]
                expected = [np.flatnonzero(valid & (codes == g)) for g in np.unique(codes[valid])]
                for a0, b0 in zip(x0['industry_fund_groups'], expected, strict=True):
                    np.testing.assert_array_equal(a0.numpy(), b0)
                np.testing.assert_array_equal(x0['pv_valid'], pv_mask[t0-c.lookback+1:t0+1, ids].T)
                np.testing.assert_array_equal(x0['fund_valid'], fund_mask[t0, ids])
            assert set(d.mask_windows) == {'pv', 'fund'}
        else:
            assert set(d.mask_windows) == {'pv_fund'}
            ids = day['ids'].numpy()
            expected = (np.load(c.data_dir/'pv_valid.npy') | np.load(c.data_dir/'fund_valid.npy'))[7:11, ids].T
            np.testing.assert_array_equal(day['x']['pv_fund_valid'], expected)
        assert d.dims['pv']==4 and d.dims['fund']==3
        assert ('state' in d.dense) == (name in ('concat','film','moe','gru_state'))
        model = build_model(name,d.dims,c).eval()
        assert torch.isfinite(model(day['x'])).all()
    # 单日窗口仍保持原模型的 [n,1] padding 语义；全空日期和单节点组可读。
    for name in c.models:
        one = replace(c, lookback=1)
        d = PanelDataset(c.data_dir, c.horizon, **input_spec(name, 1))
        assert torch.isfinite(build_model(name, d.dims, one).eval()(next(iter(PanelLoader(d, [10], c, 'cpu')))['x'])).all()
    prepare.save_groups(root, 'empty_test', np.array([[1, 2], [-1, 2], [0, 0]]),
                        np.array([[False, False], [True, True], [True, True]]),
                        np.array([[True, True], [True, True], [False, False]]))
    np.testing.assert_array_equal(np.load(root/'empty_test_indices.npy'), [1])
    np.testing.assert_array_equal(np.load(root/'empty_test_group_ptr.npy'), [0, 1])
    np.testing.assert_array_equal(np.load(root/'empty_test_day_ptr.npy'), [0, 0, 1, 1])
    # 任意名称、多维、标量及整数/布尔输入；不需要任何现有模型特征。
    import json
    path = c.data_dir/'metadata.json'
    meta = json.loads(path.read_text())
    assert set(meta) == {'features', 'labels', 'masks'}
    assert set(meta['masks']) == {'active', 'pv', 'fund', 'pv_fund'}
    np.testing.assert_array_equal(np.load(c.data_dir/meta['masks']['pv_fund']['file']), np.load(c.data_dir/'pv_valid.npy') | np.load(c.data_dir/'fund_valid.npy'))
    assert all('valid' not in v and 'type' not in v for v in meta['features'].values())
    expected_ind = ind[-t:,:-1].copy()
    expected_ind[~np.isfinite(expected_ind)] = -1
    np.testing.assert_array_equal(np.load(c.data_dir/'industry.npy'), expected_ind)
    extra = {
        'chip': (rng.normal(size=(t,n-1,4,3)).astype(np.float32), 'stock'),
        'class_code': (rng.integers(0,4,size=(t,n-1),dtype=np.int32), 'stock'),
        'macro': (rng.normal(size=(t,2,3)).astype(np.float64), 'market'),
        'flag': (rng.random(t)>.5, 'market'),
    }
    for key,(arr,scope) in extra.items():
        np.save(c.data_dir/f'{key}.npy',arr)
        meta['features'][key] = {'file': f'{key}.npy', 'scope': scope}
    path.write_text(json.dumps(meta))
    d = PanelDataset(c.data_dir, 5, {'chip': 3, 'class_code': 2, 'macro': 3, 'flag': 1})
    assert d.dims['chip'] == (4,3) and d.dims['class_code'] == 1
    assert set(d.dense) == set(extra) and not d.mask_windows
    assert not any(k.endswith('_valid') for k in next(iter(PanelLoader(d, [10], c, 'cpu')))['x'])
    seq = PanelLoader(d, np.arange(9,17), c, 'cpu')
    block = PanelLoader(d, np.arange(9,17), c, 'cpu'); block.cache = True
    for a,b in zip(seq,block,strict=True):
        for key in extra:
            torch.testing.assert_close(a['x'][key],b['x'][key])
        assert a['x']['chip'].shape[1:] == (3,4,3)
        assert a['x']['class_code'].dtype == torch.int32
        assert a['x']['macro'].dtype == torch.float64
        assert a['x']['flag'].dtype == torch.bool
    # 独立 Mask 不要求同名 Feature；active 文件名也由 metadata 控制。
    active_file = c.data_dir/'active.npy'
    active_file.rename(c.data_dir/'pool.npy')
    meta['masks']['active']['file'] = 'pool.npy'
    ok = rng.random(t) > .2
    np.save(c.data_dir/'macro_ok.npy', ok)
    meta['masks']['macro_ok'] = {'file': 'macro_ok.npy', 'scope': 'market'}
    path.write_text(json.dumps(meta))
    d = PanelDataset(c.data_dir, 5, {'chip': 3}, masks={'macro_ok': 3})
    assert set(d.mask_windows) == {'macro_ok'}
    seq = PanelLoader(d, np.arange(9,17), c, 'cpu')
    block = PanelLoader(d, np.arange(9,17), c, 'cpu'); block.cache = True
    for a,b in zip(seq,block,strict=True):
        np.testing.assert_array_equal(a['x']['macro_ok_valid'], ok[a['date_idx']-2:a['date_idx']+1])
        torch.testing.assert_close(a['x']['macro_ok_valid'], b['x']['macro_ok_valid'])
    (c.data_dir/'pool.npy').rename(active_file)
    meta['masks']['active']['file'] = 'active.npy'
    path.write_text(json.dumps(meta))
    v = torch.tensor([-1., 0., 1.])
    assert torch.isclose(loss_fn(v, v, 'ccc'), torch.tensor(0.))
    assert torch.isclose(loss_fn(-v, v, 'ccc'), torch.tensor(2.))
    assert loss_fn(v, torch.ones(3), 'ccc') is None
    d = PanelDataset(c.data_dir,c.horizon,**input_spec('base',c.lookback))
    pair = replace(c,loss='pairwise',loss_params={'pairs': 64})
    val = PanelLoader(d,np.arange(16,20),pair,'cpu')
    model = build_model('base',d.dims,pair)
    assert valid_loss(model,val,pair,torch.device('cpu')) == valid_loss(model,val,pair,torch.device('cpu'))
    assert loss_fn(torch.zeros(3),torch.ones(3),'pairwise',pair.loss_params) is None
    # 自定义目标：一次 forward 的中间结果参与损失；训练和验证共用入口。
    from trainer import batch_loss, train_epoch, fit, predict
    class AuxModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(.2))
        def forward(self, x):
            h = x['v'] * self.w
            return {'pred': h, 'hidden': h}
        def compute_loss(self, output, target, generator=None, penalty=.1):
            base = loss_fn(output['pred'], target, 'mse')
            return None if base is None else base + penalty * output['hidden'].float().square().mean()
    custom = replace(c, loss='model', loss_params={'penalty': .1}, accum=3)
    m = AuxModel()
    b = {'x': {'v': torch.tensor([1., 2., 3.])}, 'y': torch.tensor([.1, .2, float('nan')]), 'date_idx': 1}
    expected = ((m.w-.1)**2)*2.5 + .1*m.w.square()*14/3
    torch.testing.assert_close(batch_loss(m,b,custom,torch.device('cpu')),expected)
    assert np.isclose(valid_loss(m,[b],custom,torch.device('cpu')), expected.item())
    # SGD 参考：累积3个有效日、跳过无效日、最后2日取均值；裁剪一致。
    reference = AuxModel(); reference.load_state_dict(m.state_dict())
    opt = torch.optim.SGD(m.parameters(), lr=.01)
    opt_ref = torch.optim.SGD(reference.parameters(), lr=.01)
    batches = [b, b, dict(b, y=torch.full((3,),float('nan'))), b, b, b]
    train_epoch(m,batches,opt,torch.amp.GradScaler('cuda',enabled=False),custom,torch.device('cpu'))
    for count in (3,2):
        opt_ref.zero_grad(set_to_none=True)
        torch.stack([batch_loss(reference,b,custom,torch.device('cpu')) for _ in range(count)]).mean().backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(),1.)
        opt_ref.step()
    torch.testing.assert_close(m.w,reference.w)
    # 训练只读prepared，原始数据移走仍可运行。
    (root/'signal.bin').rename(root/'signal.hidden')
    run(c)
    for name in c.models:
        p = c.output/'fixed'/name
        log = pd.read_csv(p/'train_log.csv'); met = pd.read_csv(p/'metrics.csv').iloc[0]
        assert met.best_epoch == log.valid_loss.idxmin()+1
        assert np.isclose(met.valid_loss_best,log.valid_loss.min())
        a = np.load(p/'alpha.npy'); assert a.shape==(22,n-1)
    # 紧凑 Alpha 对齐原始含空位 VWAP 轴，尾部不能被预留日期延长。
    from backtest import load_data
    dates_bt, alphas, returns = load_data(root, c.output/'fixed')
    np.testing.assert_array_equal(dates_bt.to_numpy(dtype='datetime64[D]'), dates[48:-2])
    np.testing.assert_array_equal(returns, y[49:-1,:-1])
    assert all(a.shape == (20,n-1) for a in alphas.values())
    # 真实rolling入口，核验下一窗口确实收到上一个最佳checkpoint。
    import main as mr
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
    rc = replace(c, models=('gru_state',), split=RollingSplit(first_test=str(dates[40]), test_end=str(dates[-1]), train_days=24, valid_days=12, test_days=11))
    mr.run_window=checked
    try:
        with patch('trainer.valid_loss', forced_nonlast_best):
            run(rc)
    finally:
        mr.run_window=original
    p=c.output/'rolling'/'gru_state'
    np.testing.assert_array_equal(np.load(p/'alpha_dates.npy'),dates[40:])
    assert np.load(p/'alpha.npy').shape==(30,n-1)
    windows=pd.read_csv(p/'windows.csv'); assert windows.test_days.tolist()==[11,11,8] and windows.best_epoch.tolist()==[1,1,1]
    for s in make_splits(d,rc.split):
        tr,va,te=s; assert tr[-1]+d.offset<va[0] and va[-1]+d.offset<te[0]
    for i in range(1,4):
        l=pd.read_csv(p/'windows'/f'{i:03d}'/'train_log.csv')
        assert int(windows.iloc[i-1].best_epoch)==l.valid_loss.idxmin()+1
    print('PASS: preprocessing, label alignment/Z-score, 7 models, block equality, fixed fit, rolling warm-start & OOS stitching')


if __name__=='__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        test(Path(tmp))
