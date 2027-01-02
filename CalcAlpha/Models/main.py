"""实验入口：配置任务、准备共享数据、逐窗口训练、保存样本外预测。"""
import copy
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import torch

from CalcAlpha.Models.config import Config, FixedSplit, RollingSplit
from CalcAlpha.Models.dataset import PanelDataset
from CalcAlpha.Models.models import build_model, input_spec
from CalcAlpha.Models.trainer import (
    device_for, run_shared_window, save_results, seed_all, write_config,
)


def make_splits(data, split):
    # 固定窗口：Dataset.split 负责剔除跨越训练、验证边界的标签。
    stop = data.boundary(split.test_end, 'right')
    if isinstance(split, FixedSplit):
        start = data.boundary(split.start) if split.start else 0
        valid = data.boundary(split.train_end, 'right')
        test = data.boundary(split.valid_end, 'right')
        yield data.split(start, valid, test, stop)
        return

    # 滚动窗口：特征筛选的截止日必须早于验证期，避免使用未来信息。
    first = data.boundary(split.first_test)
    for domain, windows in (('features', data.windows), ('masks', data.mask_windows)):
        for name in windows:
            fit_end = data.meta[domain][name].get('fit_end')
            if fit_end:
                first = max(first, data.boundary(fit_end, 'right') + split.valid_days + data.horizon)

    for test in range(first, stop, split.test_days):
        valid = test - split.valid_days - data.horizon
        start = valid - split.train_days - data.horizon
        yield data.split(start, valid, test, min(test + split.test_days, stop))


def data_view(data, spec):
    # 多模型共享底层数组，每个模型只保留自己需要的字段和历史长度。
    view = copy.copy(data)
    view.windows = dict(spec['windows'])
    view.mask_windows = dict(spec.get('masks', {}))
    requested = dict(view.windows)
    requested.update({name + '_valid': length for name, length in view.mask_windows.items()})
    view.dense = {name: (data.dense[name][0], data.dense[name][1], length)
                  for name, length in requested.items() if name in data.dense}
    view.groups = {name: value for name, value in data.groups.items() if name in view.windows}
    view.dims = {name: value for name, value in data.dims.items() if name in view.windows}
    # localdata 每次读取一天，但模型内部仍使用完整的回看窗口。
    if not getattr(data, 'sequential', False):
        view.lookback = max(requested.values())
    return view


def transfer_weights(previous, current, old_columns, new_columns):
    # 滚动训练继承上一窗口权重；因子列变化时，按原始列号对齐输入投影。
    old, new = previous.state_dict(), current.state_dict()
    projections = {'pv_proj.weight': 'pv', 'fund_proj.weight': 'fund',
                   'temporal.proj.weight': 'pv', 'gat.proj.0.weight': 'fund'}
    for name, value in new.items():
        if name in projections:
            domain = projections[name]
            if domain in old_columns and domain in new_columns:
                positions = {int(col): i for i, col in enumerate(old_columns[domain])}
                for j, col in enumerate(new_columns[domain]):
                    i = positions.get(int(col))
                    if i is not None:
                        value[:, j].copy_(old[name][:, i])
        elif name in old and old[name].shape == value.shape:
            value.copy_(old[name])
    current.load_state_dict(new)


def window_record(data, split, number, best):
    # 保存每个窗口的日期边界、样本数和最佳轮次，便于复核样本外范围。
    row = dict(window=number, warm_start='random' if number == 1
               else f'windows/{number-1:03d}/best_model.pt', **best)
    for phase, days in zip(('train', 'valid', 'test'), split):
        row[f'{phase}_start'] = data.dates[days[0]]
        row[f'{phase}_end'] = data.dates[days[-1]]
        row[f'{phase}_days'] = len(days)
        if phase != 'test':
            row[f'{phase}_label_end'] = data.dates[days[-1] + data.horizon]
    return row


def run(cfg, tasks=None):
    # 1. 创建任务：每个模型有独立配置、设备、权重和输出目录。
    if tasks is None:
        names = (cfg.models,) if isinstance(cfg.models, str) else cfg.models
        tasks = [dict(model=name, device=cfg.device) for name in names]
    cfg = replace(cfg, models=tuple(task['model'] for task in tasks))
    torch.set_num_threads(cfg.cpu_threads)
    root = cfg.output / cfg.split.mode / cfg.label_variant
    states = []
    for task in tasks:
        name = task['model']
        device = device_for(replace(cfg, device=task['device']))
        loss = cfg.loss[name] if isinstance(cfg.loss, dict) else cfg.loss
        model_cfg = replace(cfg, models=(name,), device=str(device), loss=loss)
        states.append(dict(name=name, cfg=model_cfg, device=device,
                           spec=input_spec(name, cfg.lookback), root=root / name,
                           model=None, columns=None, predictions=[], rows=[]))
    print(json.dumps(dict(config=asdict(cfg), tasks=tasks), default=str,
                     ensure_ascii=False, indent=2), flush=True)

    # 2. 合并取数需求：数据只打开一次，不为每个模型复制数据集。
    windows, masks = {}, {}
    for state in states:
        for target, source in ((windows, state['spec']['windows']),
                               (masks, state['spec'].get('masks', {}))):
            for name, length in source.items():
                target[name] = max(target.get(name, 0), length)
    data = PanelDataset(cfg.data_dir, cfg.horizon, windows, masks, cfg.label_variant)
    splits = list(make_splits(data, cfg.split))
    rolling = isinstance(cfg.split, RollingSplit)

    # 3. 准备窗口：仅用训练期筛选因子，再构建模型并继承可匹配的权重。
    for number, split in enumerate(splits, 1):
        columns = data.select_factors(split[0], threshold=.1)
        for state in states:
            seed_all(cfg.seed + number - 1 if rolling else cfg.seed)
            view = data_view(data, state['spec'])
            previous = state['model']
            if previous is not None:
                previous.cpu()
            model = build_model(state['name'], view.dims, state['cfg'])
            if previous is not None and getattr(model, 'warm_start', True):
                transfer_weights(previous, model, state['columns'], columns)
            out = state['root'] / 'windows' / f'{number:03d}' if rolling else state['root']
            state.update(model=model, data=view, columns=columns, out=out)
            del previous, model
            write_config(state['root'], state['cfg'], state['name'], view)

        # 4. 执行窗口：共享读数，各模型独立训练、验证早停并预测测试集。
        print(f'shared window={number}/{len(splits)} models={len(states)} '
              f'train/valid/test={[len(days) for days in split]} '
              f'longest_history={data.lookback}', flush=True)
        outputs = run_shared_window(states, data, split, cfg, window=f'{number}/{len(splits)}')
        for state in states:
            best, prediction = outputs[state['name']]
            state['predictions'].append(prediction)
            state['last_best'] = best
            if rolling:
                state['rows'].append(window_record(data, split, number, best))
                pd.DataFrame(state['rows']).to_csv(state['root'] / 'windows.csv', index=False)

    # 5. 汇总输出：拼接样本外预测；save=True 时额外写入 factor_pool。
    results = []
    for state in states:
        name = state['name']
        factor = f'sjk_{name}_{cfg.split.mode}_{cfg.label_variant}_{cfg.horizon}d' if cfg.save else None
        summary = {'windows': len(splits)} if rolling else state['last_best']
        result = save_results(state['root'], state['data'], state['predictions'],
                              state['model'], summary, factor_name=factor)
        results.append(dict(model=name, **result))
    if len(results) > 1:
        pd.DataFrame(results).to_csv(cfg.output / cfg.split.mode / 'comparison.csv', index=False)
    return results


# 实验参数统一在这里修改。
EXPERIMENT = 'ccc_h1_l60_hidden64_T504V42T21'


def make_config():
    return Config(
        # 数据路径、标签和输出
        data_dir=Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk/transformer_gat_marketstate_prepared'),
        output=Path(__file__).resolve().parent / 'outputs' / EXPERIMENT,
        horizon=1, lookback=60, label_variant='zscore', save=True,

        # 时间划分；固定窗口可换成 FixedSplit(start=..., train_end=..., valid_end=..., test_end=...)。
        split=RollingSplit(first_test='2021-01-01', test_end='2024-12-31',
                           train_days=252*3, valid_days=252//2, test_days=252),

        # 模型结构与损失
        hidden=128, heads=4, layers=2, gat_layers=1, dropout=.5,
        costtrace_chunk_size=512,  # 控制模型内部计算块，与读数 block_size 独立。
        costtrace_cache_events=True,
        loss='ccc', loss_params={},

        # 优化器、学习率调度和早停
        optimizer='adamw', lr=1e-4, weight_decay=.05,
        scheduler=None,  # 改为 'plateau' 时按验证损失降低学习率。
        scheduler_params=dict(factor=.5, patience=2, threshold=1e-5, threshold_mode='abs', min_lr=1e-6),
        epochs=50, patience=6, accum=16, seed=42,

        # 计算设备与读数
        device='auto', cpu_threads=6, amp=True,
        block_size=128, gpu_cache=True, prefetch=True,
    )


if __name__ == '__main__':
    # 普通模型的多设备入口示例：
    # run(make_config(), tasks=[{'model': 'film', 'device': 'cuda:0'},
    #                           {'model': 'moe', 'device': 'cuda:1'}])

    # CostTrace 使用 localdata metadata，特征计算由模型内部完成。
    costtrace_cfg = replace(
        make_config(),
        data_dir=Path(__file__).resolve().parent / 'data' / 'costtrace_metadata.json',
        output=Path(__file__).resolve().parent / 'outputs' / 'costtrace_vlevel_h10',
        models=('costtrace_vlevel',), horizon=10, lookback=40, device='cuda:0',
    )
    run(costtrace_cfg)
