"""Shared-data multi-device training; edit the explicit configuration at the bottom."""
from dataclasses import replace
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import pandas as pd
from CalcAlpha.Models.config import Config, FixedSplit, RollingSplit
from CalcAlpha.Models.dataset import PanelDataset
from CalcAlpha.Models.models import build_model, input_spec
from CalcAlpha.Models.trainer import device_for, seed_all, write_config, save_results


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


def run(cfg, tasks=None):
    """One process, shared bounded CPU blocks, one training worker per task.

    All tasks share data_dir, labels, split, epochs and loader settings.
    Dates are aligned using the longest requested history. GPU tasks must use
    distinct devices. Phase boundaries wait for the slowest active model.
    """
    import copy
    import json
    from dataclasses import asdict
    from CalcAlpha.Models.trainer import run_shared_window

    tasks = tasks if tasks is not None else [dict(model=n, device=cfg.device) for n in
                                            ((cfg.models,) if isinstance(cfg.models, str) else cfg.models)]
    if not tasks:
        raise ValueError('tasks must not be empty')
    if min(cfg.block_size, cfg.accum, cfg.epochs, cfg.patience, cfg.lookback, cfg.cpu_threads) < 1:
        raise ValueError('Training/thread/block settings must be positive')
    supported = {'mlp', 'gru_base', 'gru_state', 'base', 'concat', 'film', 'moe', 'moe_static', 'cross_transformer', 'costtrace_vlevel'}
    names, gpu_devices, planned = set(), set(), []
    for task in tasks:
        if set(task) != {'model', 'device'}:
            raise ValueError('Each task must contain exactly model and device')
        name = task['model']
        if name not in supported or name in names:
            raise ValueError(f'Unknown or duplicate model: {name}')
        names.add(name)
        device = device_for(replace(cfg, device=task['device']))
        if device.type not in ('cuda', 'cpu'):
            raise ValueError(f'Unsupported device: {device}')
        if device.type == 'cuda':
            if not torch.cuda.is_available():
                raise ValueError(f'CUDA unavailable: {device}')
            index = device.index if device.index is not None else torch.cuda.current_device()
            if not 0 <= index < torch.cuda.device_count():
                raise ValueError(f'{device} 不存在：当前可见 GPU 数量为 {torch.cuda.device_count()}，'
                                 '编号从 0 开始；请修改文件底部 tasks 的 device')
            if index in gpu_devices:
                raise ValueError(f'{device} 被多个模型重复分配；并行模型需要不同 GPU')
            gpu_devices.add(index)
            device = torch.device('cuda', index)
        loss = cfg.loss[name] if isinstance(cfg.loss, dict) else cfg.loss
        planned.append(dict(name=name, device=device, cfg=replace(cfg, models=(name,), device=str(device), loss=loss),
                            spec=input_spec(name, cfg.lookback)))
    cfg = replace(cfg, models=tuple(state['name'] for state in planned))
    torch.set_num_threads(cfg.cpu_threads)
    print('Effective shared experiment configuration:', flush=True)
    print(json.dumps(dict(config=asdict(cfg), tasks=[dict(model=s['name'],device=str(s['device'])) for s in planned],
                          execution='shared CPU blocks; concurrent model workers; phase synchronization'),
                     default=str, ensure_ascii=False, indent=2), flush=True)
    windows, masks = {}, {}
    for state in planned:
        for target, source in ((windows, state['spec']['windows']), (masks, state['spec'].get('masks', {}))):
            for name, length in source.items():
                target[name] = max(target.get(name, 0), length)
    data = PanelDataset(cfg.data_dir, cfg.horizon, windows, masks, cfg.label_variant)
    splits = list(make_splits(data, cfg.split))
    root = cfg.output / cfg.split.mode / cfg.label_variant
    for state in planned:
        state.update(model=None, columns=None, predictions=[], rows=[], root=root / state['name'])
    rolling = isinstance(cfg.split, RollingSplit)
    for number, split in enumerate(splits, 1):
        columns = data.select_factors(split[0], threshold=.1)
        for state in planned:
            seed_all(cfg.seed + number - 1 if rolling else cfg.seed)
            view = copy.copy(data)
            view.windows = dict(state['spec']['windows'])
            view.mask_windows = dict(state['spec'].get('masks', {}))
            requested = {**view.windows, **{name+'_valid': value for name, value in view.mask_windows.items()}}
            view.dense = {name: (data.dense[name][0], data.dense[name][1], length)
                          for name, length in requested.items() if name in data.dense}
            view.groups = {name: value for name, value in data.groups.items() if name in view.windows}
            view.dims = {name: value for name, value in data.dims.items() if name in view.windows}
            view.lookback = data.lookback if getattr(data, 'sequential', False) else max((*view.windows.values(), *view.mask_windows.values()))
            previous = state['model']
            if previous is not None:
                previous.cpu()
            model = build_model(state['name'], view.dims, state['cfg'])
            if previous is not None and getattr(model, 'warm_start', True):
                transfer_weights(previous, model, state['columns'], columns)
            state.update(model=model, data=view, columns=columns,
                         out=state['root']/'windows'/f'{number:03d}' if rolling else state['root'])
            del previous, model
            write_config(state['root'], state['cfg'], state['name'], view)
        print(f'shared window={number}/{len(splits)} models={len(planned)} '
              f'train/valid/test={[len(x) for x in split]} longest_history={data.lookback}', flush=True)
        outputs = run_shared_window(planned, data, split, cfg, window=f'{number}/{len(splits)}')
        for state in planned:
            best, prediction = outputs[state['name']]
            state['predictions'].append(prediction)
            state['last_best'] = best
            if rolling:
                tr, va, te = split
                state['rows'].append(dict(window=number, train_start=data.dates[tr[0]], train_end=data.dates[tr[-1]],
                    train_label_end=data.dates[tr[-1]+data.horizon], valid_start=data.dates[va[0]], valid_end=data.dates[va[-1]],
                    valid_label_end=data.dates[va[-1]+data.horizon], test_start=data.dates[te[0]], test_end=data.dates[te[-1]],
                    train_days=len(tr), valid_days=len(va), test_days=len(te),
                    warm_start='random' if number == 1 else f'windows/{number-1:03d}/best_model.pt', **best))
                pd.DataFrame(state['rows']).to_csv(state['root']/'windows.csv', index=False)
    results = []
    for state in planned:
        name = state['name']
        factor = f'sjk_{name}_{cfg.split.mode}_{cfg.label_variant}_{cfg.horizon}d' if cfg.save else None
        results.append(dict(model=name, **save_results(state['root'], state['data'], state['predictions'],
            state['model'], {'windows':len(splits)} if rolling else state['last_best'], factor_name=factor)))
    if len(results) > 1:
        pd.DataFrame(results).to_csv(cfg.output / cfg.split.mode / 'comparison.csv', index=False)
    return results


EXPERIMENT = 'ccc_h1_l60_hidden64_T504V42T21'

def make_config():
    return Config(
        # 实验输出
        output=Path(__file__).resolve().parent / 'outputs' / EXPERIMENT,

        # 数据参数
        data_dir=Path('/data/shanghai/xujiayi/workflow/data/stock/model_input/sjk/transformer_gat_marketstate_prepared'),
        horizon=1,
        lookback=60,
        label_variant='zscore',
        save=True,  # 本地预测始终保存；True 时额外写入 factor_pool

        # 固定划分
        # split=FixedSplit(
        #     start='2016-01-01',
        #     train_end='2022-12-31',
        #     valid_end='2023-12-31',
        #     test_end='2024-12-31',
        # ),

        # 滚动划分
        split=RollingSplit(
            first_test='2021-01-01',
            test_end='2024-12-31',
            train_days=252*3,
            valid_days=252//2,
            test_days=252,
        ),

        # 模型结构
        hidden=128,
        heads=4,
        layers=2,
        gat_layers=1,
        dropout=.5,

        # 损失函数
        loss='ccc',
        loss_params={},

        # 优化器
        optimizer='adamw',
        lr=1e-4,
        weight_decay=0.05,

        # 学习率调度
        scheduler=None, # 'plateau'
        scheduler_params=dict(
            factor=.5,
            patience=2,
            threshold=1e-5,
            threshold_mode='abs',
            min_lr=1e-6,
        ),

        # 训练控制
        epochs=50,
        patience=6,
        accum=16,
        seed=42,

        # 计算设备
        device='auto',
        cpu_threads=6,
        amp=True,

        # 数据加载
        block_size=128,
        gpu_cache=True,
        prefetch=True,
    )


if __name__ == '__main__':
    
    # run(
    #     cfg=make_config(),
    #     tasks=[
    #         {'model': 'film', 'device': 'cuda:1'},
    #         {'model': 'moe', 'device': 'cuda:2'},
    #         {'model': 'base', 'device': 'cuda:3'},
    #         {'model': 'concat', 'device': 'cuda:4'},
    #         {'model': 'gru_base', 'device': 'cuda:5'},
    #         {'model': 'cross_transformer', 'device': 'cuda:6'},
    #         {'model': 'mlp', 'device': 'cuda:7'},
    #     ],
    # )

    costtrace_cfg = make_config()
    costtrace_cfg = replace(
        costtrace_cfg,
        output=Path(__file__).resolve().parent / 'outputs' / 'costtrace_vlevel_h10',
        horizon=10,
        lookback=40,
        models=('costtrace_vlevel',),
        data_dir=Path(__file__).resolve().parent / 'data' / 'costtrace_metadata.json',
        device='cuda:0',
        save=True,
    )
    run(
        cfg=costtrace_cfg,
        tasks=[{'model': 'costtrace_vlevel', 'device': 'cuda:0'}],
    )
