"""Average the six selected, axis-aligned float32 prediction binaries."""
import argparse
from pathlib import Path

import numpy as np


MODELS = (
    #'sjk_moe_rolling_zscore_1d',
    #'sjk_film_rolling_zscore_1d',
    'sjk_cross_transformer_rolling_zscore_1d',
    'sjk_mlp_rolling_zscore_1d',
    'sjk_lightgbm',
    'sjk_elastic_net',
    'sjk_base_rolling_zscore_1d',
    'sjk_gru_base_rolling_zscore_1d'
)


def run(folder, output=None):
    """Inputs must share the same date/stock axes, as in factor_pool."""
    folder = Path(folder)
    paths = [folder / f'{name}.bin' for name in MODELS]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing prediction files:\n' + '\n'.join(missing))
    sizes = {path.stat().st_size for path in paths}
    if len(sizes) != 1 or next(iter(sizes)) == 0 or next(iter(sizes)) % 4:
        raise ValueError('Inputs must have matching, nonempty float32 binary sizes')
    output = Path(output) if output is not None else folder / 'sjk_all_model_mean.bin'
    if output.resolve() in {path.resolve() for path in paths}:
        raise ValueError('Output must not overwrite an input')
    arrays = [np.memmap(path, dtype='<f4', mode='r') for path in paths]
    output.parent.mkdir(parents=True, exist_ok=True)
    result = np.memmap(output, dtype='<f4', mode='w+', shape=arrays[0].shape)
    for start in range(0, len(result), 1_000_000):
        stop = min(start + 1_000_000, len(result))
        total = np.zeros(stop - start, dtype=np.float64)
        count = np.zeros(stop - start, dtype=np.uint8)
        for values in arrays:
            chunk = values[start:stop]
            valid = np.isfinite(chunk)
            total += np.where(valid, chunk, 0)
            count += valid
        mean = np.full(stop - start, np.nan, dtype=np.float64)
        np.divide(total, count, out=mean, where=count > 0)
        result[start:stop] = mean
    result.flush()
    del result
    print(output)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path,
                        default=Path(__file__).resolve().parents[3] / 'outputs/sjk')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run(args.input_dir, args.output)
