"""汇总同一实验已完成模型，统一进行 1 日 VWAP 回测。"""
import pandas as pd
from backtest import run
from run_template import make_config


if __name__ == '__main__':
    cfg = make_config()
    models_dir = cfg.output / cfg.split.mode
    dirs = sorted(p for p in models_dir.iterdir() if p.is_dir() and (p/'config.json').is_file())
    if not dirs or any(not (p/'metrics.csv').is_file() for p in dirs):
        raise ValueError('没有已完成的实验，或仍有模型未完成；请检查训练日志')
    # 每个模型的训练摘要已由 Trainer 独立输出；在训练完成后统一汇总。
    summary = pd.concat([pd.read_csv(p/'metrics.csv').assign(model=p.name) for p in dirs], ignore_index=True)
    summary.to_csv(models_dir/'comparison.csv', index=False)
    print(summary.to_string(index=False))
    run(models_dir=models_dir, output=cfg.output/f'backtest_{cfg.split.mode}_1d')
