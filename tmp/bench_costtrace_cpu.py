"""CPU timing of CostTrace using one real date replayed from RAM."""
import gc
import json
import os
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.Models.config import Config
from GetData import DataPool
from CalcAlpha.Models.losses import loss_fn
from CalcAlpha.Models.models import input_spec
from CalcAlpha.Models.models.costtrace_vlevel import CostTraceVLevel


def timed(fn, repeats=3):
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        durations.append(perf_counter()-start)
    return round(median(durations), 6)


torch.set_num_threads(2)
torch.manual_seed(42)
metadata = Path(__file__).resolve().parents[1]/'CalcAlpha/Models/data/costtrace_metadata.json'
spec = input_spec('costtrace_vlevel', 40)
print('Opening Z: localdata (CPU only)...', flush=True)
start = perf_counter()
meta = json.loads(metadata.read_text(encoding='utf-8'))
pool = DataPool()
dates,ticks = pool.axis.trade_dates,pool.axis.ticks
arrays = {k:pool.load(v['field']) for k,v in meta['features'].items()}
opened = perf_counter()-start
day = int(dates.searchsorted(np.datetime64('2020-05-29')))
print(f'Opened in {opened:.2f}s; reading all {len(ticks)} stocks for {dates[day]}...', flush=True)
start = perf_counter()
source = {k:np.array(a[day,...,:len(ticks)],dtype=np.float32,copy=True) for k,a in arrays.items()}
read_seconds = perf_counter()-start
print(f'Full raw date read: {read_seconds:.3f}s', flush=True)
start = perf_counter()
with np.errstate(divide='ignore',invalid='ignore'):
    labels = np.log(np.asarray(arrays['close'][day+10,:len(ticks)],dtype=np.float64)/source['close'])
finite = np.isfinite(labels)
labels[finite]=(labels[finite]-labels[finite].mean())/max(labels[finite].std(),1e-8)
labels=labels.astype(np.float32)
active = np.flatnonzero(np.isfinite(labels))
label_seconds = perf_counter()-start
report = dict(device='cpu', threads=2, python=platform.python_version(),
              torch=torch.__version__, date=str(dates[day]),
              full_stocks=len(ticks), mmap_open_seconds=opened,
              full_raw_read_seconds=read_seconds, full_label_seconds=label_seconds,
              method='One real date replayed 40 times from RAM; CPU FP32; hidden=128; checkpoint chunk=128. Compute benchmark only: no tradable filter (tradable_t.bin access denied).',
              samples=[])
for n in (8, 32, 64):
    ids = active[:n]
    raw = {k:torch.from_numpy(np.ascontiguousarray(v[...,ids])) for k,v in source.items()}
    target = torch.from_numpy(labels[ids])
    model = CostTraceVLevel(Config(hidden=128,dropout=.5,amp=False))
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.05)
    warm = dict(raw,_warmup=True,_make_events=True)
    for _ in range(40):
        model.update_stream(warm)
    fast = dict(raw,_warmup=True,_make_events=False)
    warm_seconds = timed(lambda:model.update_stream(fast,make_events=False),repeats=5)
    feature_seconds = timed(lambda:model.update_stream(raw))
    features = model.update_stream(raw)
    model.eval()
    with torch.no_grad():
        model(features)
        inference_seconds = timed(lambda:model(features))
    model.train()
    forwards, backwards, updates = [], [], []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        start = perf_counter()
        prediction = model(features)
        loss = loss_fn(prediction,target,'ccc')
        forwards.append(perf_counter()-start)
        assert loss is not None and torch.isfinite(loss)
        start = perf_counter()
        loss.backward()
        backwards.append(perf_counter()-start)
        start = perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        updates.append(perf_counter()-start)
    row = dict(stocks=n,lookback=40,minutes=241,
               early_warmup_day_seconds=warm_seconds,
               feature_day_seconds=feature_seconds,inference_seconds=inference_seconds,
               train_forward_seconds=median(forwards),backward_seconds=median(backwards),
               optimizer_seconds=median(updates),rss_mib=psutil.Process(os.getpid()).memory_info().rss/2**20)
    row['training_day_compute_seconds'] = feature_seconds+median(forwards)+median(backwards)+median(updates)
    report['samples'].append(row)
    print(json.dumps(row),flush=True)
    del optimizer, model, features, prediction, loss, raw
    gc.collect()
pool.close()
output = Path(__file__).with_name('costtrace_cpu_speed.json')
output.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(f'Results saved to {output}',flush=True)
