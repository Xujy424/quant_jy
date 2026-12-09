"""固定 train/valid/test；修改 config.py 后直接运行。"""
import pandas as pd
from config import Config
from dataset import PanelDataset
from models import build_model, input_spec
from trainer import device_for, seed_all, write_config, run_window, save_results


def run(cfg):
    device = device_for(cfg)
    root = cfg.output / 'fixed'
    results = []
    for name in cfg.models:
        seed_all(cfg.seed)
        data = PanelDataset(cfg.data_dir, cfg.horizon, **input_spec(name, cfg.lookback))
        v, t, e = [data.boundary(d, 'right') for d in (cfg.train_end, cfg.valid_end, cfg.test_end)]
        splits = data.split(0, v, t, e)
        model = build_model(name, data.dims, cfg)
        out = root / name
        write_config(out, cfg, name, data)
        print(f'{name}: train/valid/test = {[len(x) for x in splits]}', flush=True)
        best, pred = run_window(model, data, splits, cfg, out, device)
        results.append(dict(model=name, **save_results(out, data, [pred], model, best)))
        del model, data
    pd.DataFrame(results).to_csv(root/'comparison.csv', index=False)
    return results


if __name__ == '__main__':
    run(Config())
