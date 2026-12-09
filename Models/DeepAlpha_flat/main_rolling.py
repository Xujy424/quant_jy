"""固定长度滚动训练；最佳valid loss权重接续，拼接无重叠test预测。"""
import pandas as pd
from config import Config
from dataset import PanelDataset
from models import build_model, input_spec
from trainer import device_for, seed_all, write_config, run_window, save_results


def rolling_splits(data, cfg):
    first = data.boundary(cfg.rolling_first_test)
    stop = data.boundary(cfg.test_end, 'right')
    if first >= stop or first < cfg.train_days + cfg.valid_days or cfg.test_days < 1:
        raise ValueError('首个滚动测试日之前的历史不足，或测试区间为空')
    for test in range(first, stop, cfg.test_days):
        valid = test - cfg.valid_days
        start = valid - cfg.train_days
        yield data.split(start, valid, test, min(test+cfg.test_days, stop))


def run(cfg):
    device = device_for(cfg)
    root = cfg.output / 'rolling'
    results = []
    for name in cfg.models:
        seed_all(cfg.seed)
        data = PanelDataset(cfg.data_dir, cfg.horizon, **input_spec(name, cfg.lookback))
        splits = list(rolling_splits(data, cfg))
        # 只初始化一次网络；fit结束后自动恢复最佳权重，下一窗口直接续训。
        model = build_model(name, data.dims, cfg)
        out = root / name
        write_config(out, cfg, name, data)
        predictions, rows = [], []
        for i, split in enumerate(splits, 1):
            seed_all(cfg.seed + i - 1)
            tr, va, te = split
            window = out / 'windows' / f'{i:03d}'
            print(f'{name} window={i}/{len(splits)} test={data.dates[te[0]]}~{data.dates[te[-1]]}', flush=True)
            best, pred = run_window(model, data, split, cfg, window, device)
            predictions.append(pred)
            rows.append(dict(window=i, train_start=data.dates[tr[0]], train_end=data.dates[tr[-1]],
                             train_label_end=data.dates[tr[-1]+data.offset],
                             valid_start=data.dates[va[0]], valid_end=data.dates[va[-1]],
                             valid_label_end=data.dates[va[-1]+data.offset],
                             test_start=data.dates[te[0]], test_end=data.dates[te[-1]],
                             train_days=len(tr), valid_days=len(va), test_days=len(te),
                             warm_start='random' if i == 1 else f'windows/{i-1:03d}/best_model.pt', **best))
            pd.DataFrame(rows).to_csv(out/'windows.csv', index=False)
        results.append(dict(model=name, **save_results(out, data, predictions, model, {'windows': len(splits)})))
        del model, data
    pd.DataFrame(results).to_csv(root/'comparison.csv', index=False)
    return results


if __name__ == '__main__':
    run(Config())
