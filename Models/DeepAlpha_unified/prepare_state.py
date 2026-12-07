"""将 monitor 压缩包整理为因子日期轴的 float32 状态矩阵。
不猜测日期；仅用历史数据标准化，不向后填充，不纳入PIT不明的宏观指标。
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from config import DataConfig
import numpy as np
import pandas as pd

# 选择覆盖较长、含义相对明确的市场交易状态；保留原始全体标量供复核。
SELECT = {
    'moneyflow': ['active_buy_ratio', 'amount_change', 'balance_change', 'etf_net_subscription_ratio', 'top_share', 'turnover'],
    'risk': ['average_correlation', 'cross_section_dispersion', 'downside_correlation', 'downside_resonance', 'extreme_loss_ratio', 'limit_down_ratio', 'negative_return_ratio', 'realized_volatility', 'rv_ratio', 'worst_rolling_loss'],
    'style': ['amount_share', 'beta_spread', 'growth_value_spread', 'new_high_low_share', 'pb_return_spread', 'pe_return_spread', 'relative_return', 'rotation_speed', 'size_spread'],
}
# 这些指标的原始计算口径未给出；即使滞后一日也不能证明其PIT正确性。


def prepare(zip_path, out, monitor_dates, factor_dates, train_end='2020-12-31', window=252, min_periods=60):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as z:
        raw = {'/'.join(p.split('/')[-2:])[:-4]: np.frombuffer(z.read(p), dtype='<f4')
               for p in sorted(z.namelist()) if p.endswith('.bin')}
    md = np.load(monitor_dates, allow_pickle=True).astype('datetime64[D]')
    fd = np.load(factor_dates, allow_pickle=True).astype('datetime64[D]')
    n = len(md)
    valid = ~np.isnat(md)
    k = int(valid.sum())
    if not valid[:k].all() or valid[k:].any() or np.any(md[1:k] <= md[:k-1]):
        raise ValueError('monitor 日期轴必须递增且仅尾部允许 NaT')
    if np.isnat(fd).any() or np.any(fd[1:] <= fd[:-1]):
        raise ValueError('因子日期轴无效')
    ix = np.searchsorted(md[:k], fd)
    if np.any(ix >= k) or np.any(md[ix] != fd) or np.any(ix == 0):
        raise ValueError('市场日期无法精确匹配或缺少前一交易日')
    df = pd.DataFrame({key: a[:k] for key,a in raw.items() if len(a)==n}).replace([np.inf,-np.inf],np.nan)
    selected = pd.DataFrame({f'{g}/{name}': df[f'{g}/{name}'] for g,names in SELECT.items() for name in names})
    p = df['style/index_level'].where(df['style/index_level']>0)
    for h in (5,20,60): selected[f'trend/index_ret_{h}'] = p/p.shift(h)-1
    selected['trend/index_drawdown_60'] = p/p.rolling(60,min_periods=60).max()-1
    selected = selected.replace([np.inf,-np.inf],np.nan)
    hist = selected.shift(1).rolling(window,min_periods=min_periods)
    standardized = ((selected-hist.mean())/hist.std(ddof=0).where(lambda x:x>1e-10)).clip(-5,5)
    a = standardized.iloc[ix].reset_index(drop=True)
    b = standardized.iloc[ix-1].reset_index(drop=True)
    train = fd <= np.datetime64(train_end)
    if not train.any(): raise ValueError('训练期无日期')
    def gap(s):
        m=s.isna(); return int(m.groupby((~m).cumsum()).sum().max())
    audit = pd.DataFrame({'feature':a.columns,'coverage_train_t':a.loc[train].notna().mean().values,
        'coverage_train_lag1':b.loc[train].notna().mean().values,
        'max_gap_train_t':a.loc[train].apply(gap).values,'max_gap_train_lag1':b.loc[train].apply(gap).values,
        'coverage_t':a.notna().mean().values,'coverage_t_minus_1':b.notna().mean().values})
    keep = (audit.coverage_train_t>=.95)&(audit.coverage_train_lag1>=.95)&(audit.max_gap_train_t<=20)&(audit.max_gap_train_lag1<=20)
    audit['keep']=keep; audit.to_csv(out/'state_coverage.csv',index=False,encoding='utf-8-sig')
    names=a.columns[keep.to_numpy()]; a=a[names]; b=b[names]
    if not len(names): raise ValueError('所有状态指标均被筛除')
    for frame,name in [(a,'market_state.bin'),(b,'market_state_lag1.bin')]:
        frame.fillna(0).to_numpy(dtype='<f4').tofile(out/name)
    np.save(out/'market_state_names.npy',names.to_numpy(dtype=str))
    np.save(out/'market_state_dates.npy',fd)
    np.save(out/'market_state_lag1_source_dates.npy',md[ix-1])
    np.save(out/'market_row_index.npy',ix.astype(np.int32))
    meta={'dtype':'<f4','shape':list(a.shape),'rolling_window':window,'min_periods':min_periods,'train_end':train_end,'missing':'zero after normalization','coverage_threshold':.95,'max_gap':20,'source_first_row':int(ix[0]),'source_last_row':int(ix[-1])}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(meta)


if __name__=='__main__':
    cfg = DataConfig()
    p = argparse.ArgumentParser()
    p.add_argument('zip', type=Path)
    p.add_argument('--root', type=Path, default=cfg.root)
    p.add_argument('--monitor-dates', type=Path, default=Path('dates.npy'))
    p.add_argument('--factor-dates', type=Path, default=Path(cfg.dates_file))
    p.add_argument('--train-end', default=cfg.train_end)
    p.add_argument('--out', type=Path, default=cfg.state_dir)
    a = p.parse_args()
    prepare(a.root / a.zip, a.root / a.out, a.root / a.monitor_dates,
            a.root / a.factor_dates, a.train_end)
