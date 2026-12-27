"""统一固定/滚动实验入口；仅修改 Config 即可切换。"""
from dataclasses import replace
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import pandas as pd
from config import Config, FixedSplit, RollingSplit
from dataset import PanelDataset
from models import build_model, input_spec
from trainer import device_for, seed_all, write_config, run_window, save_results


def transfer_weights(previous, current, old_columns, new_columns):
    """相同结构参数继承；输入投影按原始因子列对齐。"""
    old = previous.state_dict()
    new = current.state_dict()
    projections = {'pv_proj.weight': 'pv', 'fund_proj.weight': 'fund',
                   'temporal.proj.weight': 'pv', 'gat.proj.0.weight': 'fund'}
    for key, value in new.items():
        if key in projections:
            domain = projections[key]
            if domain in old_columns and domain in new_columns:
                positions = {int(col): i for i, col in enumerate(old_columns[domain])}
                for j, col in enumerate(new_columns[domain]):
                    i = positions.get(int(col))
                    if i is not None:
                        value[:, j].copy_(old[key][:, i])
        elif key in old and old[key].shape == value.shape:
            value.copy_(old[key])
    current.load_state_dict(new)


def make_splits(data, split):
    """生成固定或滚动时间窗口；标签跨界仍由 Dataset.split 统一剔除。"""
    stop = data.boundary(split.test_end, 'right')
    if isinstance(split, FixedSplit):
        start = data.boundary(split.start) if split.start else 0
        valid = data.boundary(split.train_end, 'right')
        test = data.boundary(split.valid_end, 'right')
        yield data.split(start, valid, test, stop)
    elif isinstance(split, RollingSplit):
        first = data.boundary(split.first_test)
        for domain, names in (('features', data.windows), ('masks', data.mask_windows)):
            for name in names:
                fit_end = data.meta[domain][name].get('fit_end')
                if fit_end:
                    first = max(first, data.boundary(fit_end, 'right') + split.valid_days + data.horizon)
        if first >= stop or first < split.train_days + split.valid_days + 2 * data.horizon or min(split.train_days, split.valid_days, split.test_days) < 1:
            raise ValueError('滚动窗口长度或测试区间错误')
        for test in range(first, stop, split.test_days):
            valid = test - split.valid_days - data.horizon
            start = valid - split.train_days - data.horizon
            yield data.split(start, valid, test, min(test+split.test_days, stop))
    else:
        raise TypeError('未知划分模式')


def run(cfg):
    root = cfg.output / cfg.split.mode
    results = []
    for name in cfg.models:
        # 支持全模型同一损失，也支持按模型选择损失。
        c = replace(cfg, loss=cfg.loss[name]) if isinstance(cfg.loss, dict) else cfg
        device = device_for(c)
        seed_all(c.seed)
        data = PanelDataset(c.data_dir, c.horizon, **input_spec(name, c.lookback), label_variant=c.label_variant)
        splits = list(make_splits(data, c.split))
        model, previous_columns = None, None
        out = root / c.label_variant / name
        write_config(out, c, name, data)
        predictions, rows = [], []
        rolling = isinstance(c.split, RollingSplit)
        for i, split in enumerate(splits, 1):
            if rolling:
                seed_all(c.seed + i - 1)
            tr, va, te = split
            window = out/'windows'/f'{i:03d}' if rolling else out
            print(f'{name} window={i}/{len(splits)} train/valid/test={[len(x) for x in split]} test={data.dates[te[0]]}~{data.dates[te[-1]]}', flush=True)
            columns = data.select_factors(tr, threshold=0.1)
            previous = model
            model = build_model(name, data.dims, c)
            if previous is not None and getattr(model, 'warm_start', True) and isinstance(model, torch.nn.Module):
                transfer_weights(previous, model, previous_columns, columns)
            previous_columns = columns
            best, pred = run_window(model, data, split, c, window, device)
            predictions.append(pred)
            if rolling:
                rows.append(dict(
                    window=i, 
                    train_start=data.dates[tr[0]], 
                    train_end=data.dates[tr[-1]],
                    train_label_end=data.dates[tr[-1]+data.horizon],
                    valid_start=data.dates[va[0]], 
                    valid_end=data.dates[va[-1]],
                    valid_label_end=data.dates[va[-1]+data.horizon],
                    test_start=data.dates[te[0]], 
                    test_end=data.dates[te[-1]],
                    train_days=len(tr), valid_days=len(va), test_days=len(te),
                    warm_start=('fresh' if not getattr(model, 'warm_start', True) else
                                'random' if i == 1 else f'windows/{i-1:03d}/best_model.pt'), **best
                ))
                pd.DataFrame(rows).to_csv(out/'windows.csv', index=False)
        extra = {'windows': len(splits)} if rolling else best
        factor_name = f'sjk_{name}_{c.split.mode}_{c.label_variant}_{c.horizon}d' if c.save else None
        results.append(dict(model=name, **save_results(
            out, data, predictions, model, extra, factor_name=factor_name)))
        del model, data
    # 多模型串行才写公共汇总；独立进程各自保存 metrics.csv，避免覆盖。
    if len(results) > 1:
        pd.DataFrame(results).to_csv(root/'comparison.csv', index=False)
    return results


if __name__ == '__main__':
    run(Config())
