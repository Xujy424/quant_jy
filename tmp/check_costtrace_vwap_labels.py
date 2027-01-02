"""Check VWAP label source, original axes and the prepare-label normalization."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from CalcAlpha.Models.data.costtrace import prepare
from CalcAlpha.Models.dataset import PanelDataset
from CalcAlpha.baseline.cal_weight.backbone import process_features

root=ROOT/'tmp/vwap_label_check'
source=root/'stock/model_input/sjk';source.mkdir(parents=True,exist_ok=True)
source_dates=np.array(['2020-01-02','2020-01-03','2020-01-04','2020-01-05','2020-01-06','NaT'],dtype=object)
source_ticks=np.array(['000003','000001','000005','000002','0','0'])
np.save(source/'factor_trade_dates.npy',source_dates)
np.save(source/'stock_tick.npy',source_ticks)
returns=np.array([[1.,2.,3.,4.,np.nan,np.nan],[-.1,.4,.03,2.,np.nan,np.nan],
                  [.3,-.1,.1,.8,np.nan,np.nan],[.1,.1,.1,.1,np.nan,np.nan],
                  [1.,-.7,.03,.4,np.nan,np.nan],[999.,999.,999.,999.,np.nan,np.nan]])
returns.tofile(source/'vwap_ret.bin')
(returns*2).astype(np.float32).tofile(source/'vwap_ret_5.bin')
metadata=prepare(root/'metadata.json')
meta=json.loads(metadata.read_text(encoding='utf-8'))
dates=np.arange('2020-01-01','2020-01-08',dtype='datetime64[D]')
ticks=np.array(['000001','000002','000003','000004','000005','000006'])
active=np.ones((len(dates),len(ticks)),dtype=np.float32);active[2,2]=np.nan;active[4,1]=0

class Pool:
    def __init__(self,*args):self.root=root;self.axis=SimpleNamespace(trade_dates=dates,ticks=ticks)
    def load(self,name):
        if name=='basic/tradable_t':return active
        shape=(len(dates),241,len(ticks)) if name.startswith('m_essentials/') else (len(dates),len(ticks))
        return np.ones(shape,dtype=np.float32)

with patch('GetData.DataPool',Pool):
    for horizon in (1,5):
        data=PanelDataset(metadata,horizon,{name:1 for name in meta['features']})
        assert data.vwap_returns.dtype.itemsize == (8 if horizon==1 else 4)
        values=returns if horizon==1 else (returns*2).astype(np.float32)
        for day in range(len(dates)):
            expected=np.full(len(ticks),np.nan,dtype=np.float32)
            # Jan 1 不在收益源轴中；Jan 6 是最后有效源日期，不能读入保留行。
            source_day=day-1
            if 0<=source_day<4:
                row=np.full(len(ticks),np.nan)
                row[[0,1,2,4]]=values[source_day+1,[1,3,0,2]]
                _,y,eligible=process_features(np.ones((1,len(ticks))),active[day]==1,raw_y=row)
                if y is not None:expected[eligible]=y
            np.testing.assert_array_equal(data.raw_label(day),expected)
        print('PASS horizon',horizon,'VWAP row+1, axis reordering, missing stocks, tradable mask, winsor/zscore, constant/tail rows')
assert meta['labels']['1']['file'].endswith('vwap_ret.bin')
assert meta['labels']['5']['file'].endswith('vwap_ret_5.bin')
print('PASS metadata selects existing VWAP sources without creating feature datasets')
