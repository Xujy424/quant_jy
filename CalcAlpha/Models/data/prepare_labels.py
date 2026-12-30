"""在已有 prepared 目录生成多版本标签；不重新计算特征。"""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.stats import yeojohnson
from numpy.lib.format import open_memmap

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from CalcAlpha.Models.config import Config

# 固定变换参数，不利用验证/测试期估计参数。
MAD_K = 5.0
ASINH_SCALE = 1.0
YJ_LAMBDA = 0.5


def standardize(x):
    if x.size < 2:
        return x
    std = x.std(dtype=np.float64)
    if std < 1e-8:
        return np.zeros_like(x)
    return ((x - x.mean(dtype=np.float64)) / std).astype(np.float32)


def transform(x, method):
    if method == 'zscore':
        return standardize(x)
    if method == 'mad':
        median = np.median(x)
        mad = 1.4826 * np.median(np.abs(x - median))
        if mad > 1e-8:
            x = np.clip(x, median - MAD_K * mad, median + MAD_K * mad)
    elif method == 'asinh':
        x = np.arcsinh(x / ASINH_SCALE)
    elif method == 'yeojohnson':
        x = yeojohnson(x, YJ_LAMBDA)
    else:
        raise ValueError(method)
    return standardize(x)


def main():
    root = Path(Config().data_dir)
    meta = json.loads((root / 'metadata.json').read_text(encoding='utf-8'))
    for horizon, spec in meta['labels'].items():
        source = root / spec['file']
        original = np.load(source, mmap_mode='r')
        for method in ('zscore', 'mad', 'asinh', 'yeojohnson'):
            # zscore 直接复用 prepare 原标签，避免重复生成。
            if method == 'zscore':
                continue
            output = root / f"{source.stem}_{method}.npy"
            dest = open_memmap(output, mode='w+', dtype=np.float32, shape=original.shape)
            for t in range(original.shape[0]):
                row = np.asarray(original[t])
                valid = np.isfinite(row)
                dest[t] = np.nan
                if valid.sum() >= 2:
                    dest[t, valid] = transform(row[valid].astype(np.float64), method)
            dest.flush()
            print(f'{horizon}d {method}: {output}', flush=True)


if __name__ == '__main__':
    main()
