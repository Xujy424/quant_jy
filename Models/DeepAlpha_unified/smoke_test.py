"""合成小数据端到端测试；不依赖真实 signal.bin。"""
import gc
import json
import tempfile
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import Config
from data import Store, build_loaders
from train import fit, seed_all


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)

    # Windows 下避免 memmap 占用导致临时目录清理异常。
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        p = Path(tmp)
        c = Config()
        c.data.root = p

        t, n, f = 36, 10, 5

        # 1. 构建数据轴
        dates = pd.bdate_range(
            '2020-01-01', periods=t
        ).strftime('%Y-%m-%d').to_numpy(dtype=str)

        np.save(p / 'factor_trade_dates.npy', dates)
        np.save(
            p / 'stock_tick.npy',
            np.array([f'{i:06d}' for i in range(1, n)] + ['0'])
        )
        np.save(
            p / 'factor_name.npy',
            ['tick001', 'snap001', 'day001', 'fund001', 'con001']
        )

        # 2. 构建因子数据，模拟不同类型的缺失值
        x = rng.normal(size=(t, f, n)).astype('float32')
        x[rng.random(x.shape) < .2] = np.nan

        x[:, :, -1] = np.nan    # 填充股票
        x[:, :3, 0] = np.nan   # 价量分支全部缺失
        x[:, 3:, 1] = np.nan   # 基本面分支全部缺失
        x[10, :, 2] = np.nan   # 某日全部因子缺失

        x.tofile(p / 'signal.bin')

        # 3. 构建 VWAP 收益数据
        y = rng.normal(0, .02, (t, n)).astype('float64')
        y[-1] = np.nan
        y[8, 4] = np.nan
        y.tofile(p / 'vwap_ret.bin')

        # 4. 构建行业编码二进制文件
        # 与真实 industry_aligned.bin 保持相同存储格式。
        industry = np.tile(
            np.arange(n) % 3, (t, 1)
        ).astype('<i4')

        industry[:, 3] = -1
        industry[:, -1] = -1

        industry_path = p / c.data.industry_file
        industry.tofile(industry_path)

        assert industry_path.stat().st_size == t * n * 4

        # 验证行业二进制文件读取结果
        mapped = np.memmap(
            industry_path,
            dtype='<i4',
            mode='r',
            shape=(t, n)
        )

        assert np.array_equal(mapped, industry)
        del mapped

        print('PASS: industry binary format and values')

        # 5. 小规模模型及训练配置
        c.data.lookback = 3
        c.data.train_end = dates[19]
        c.data.valid_end = dates[27]
        c.data.test_end = dates[-1]

        c.model.hidden = 16
        c.model.layers = 1

        c.train.epochs = 1
        c.train.accum = 2
        c.train.pairs = 64
        c.train.device = 'cpu'

        # 6. 构建市场状态数据
        state_dir = p / 'market_state'
        state_dir.mkdir()

        state = rng.normal(size=(t, 4)).astype('float32')
        state.tofile(state_dir / 'market_state.bin')

        lag = np.vstack([
            np.zeros((1, 4), dtype='float32'),
            state[:-1]
        ])

        lag.tofile(state_dir / 'market_state_lag1.bin')

        np.save(
            state_dir / 'market_state_dates.npy',
            dates
        )

        np.save(
            state_dir / 'market_state_names.npy',
            np.array(['state_1', 'state_2', 'state_3', 'state_4'])
        )

        metadata = {
            'shape': [t, 4],
            'train_end': c.data.train_end
        }

        (state_dir / 'metadata.json').write_text(
            json.dumps(metadata),
            encoding='utf-8'
        )

        # 7. 检验市场状态路径及时间对齐
        c.data.state_lag = 1
        store = Store(c.data, use_state=True)

        assert np.array_equal(store.state, lag)

        c.data.state_lag = 0
        store_t0 = Store(c.data, use_state=True)

        assert np.array_equal(store_t0.state, state)

        del store_t0
        c.data.state_lag = 1

        print('PASS: market_state paths and both state lags')

        # 8. 检验标签偏移及 NaN 处理
        b = store.sample(9)
        ids = b['ids'].numpy()

        # T 日因子对应 T+1 至 T+2 的 VWAP 收益。
        assert np.allclose(
            b['y'].numpy(),
            y[10, ids],
            equal_nan=True
        )

        assert torch.isfinite(b['x_pv']).all()
        assert torch.isfinite(b['x_fund']).all()

        # 股票0：价量分支全部缺失。
        assert b['padding'][0].all()

        # 股票1：基本面分支全部缺失。
        assert not b['fund_valid'][1]

        print('PASS: shifted VWAP label and NaN handling')

        # 9. 四个模型端到端训练测试
        for name in ('base', 'concat', 'film', 'moe'):
            print(f'\nTesting model: {name}')

            seed_all(42)

            model = importlib.import_module(
                'model_' + name
            ).Model(
                store.dims,
                c.data.lookback,
                c.model
            )

            loaders = build_loaders(store, c.train)

            result = fit(
                model,
                loaders,
                c.train,
                p / name,
                store
            )

            assert np.isfinite(result['RankIC'])
            assert (p / name / 'alpha.npy').exists()

            print(f"PASS: {name}, RankIC={result['RankIC']:.6f}")

            del model, loaders, result

        # 10. 主动释放 memmap 引用
        del b, store
        gc.collect()

        print('\nPASS: all four models and end-to-end tests')


if __name__ == '__main__':
    main()