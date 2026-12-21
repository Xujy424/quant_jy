"""真实行情只读对照：旧版按此前逐分钟循环实现重建，不写因子池。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
import cProfile
import io
import json
import pstats
import time
import numpy as np
from GetData import DataPool
from CalcFactor.开源.smart_money_3 import SmartMoney3, SmartMoneyConfig, window_components, minute_components


def original_components(days, cfg):
    prepared = []
    for close, volume in days:
        price, vol = close[1:], volume[1:]
        ret = np.divide(price, close[:-1], out=np.full_like(price, np.nan),
                        where=np.isfinite(close[:-1]) & (close[:-1] > 0)) - 1
        valid = np.isfinite(price) & (price > 0) & np.isfinite(vol) & (vol > 0)
        score = np.full_like(price, np.nan)
        score[valid] = np.abs(ret[valid]) / vol[valid] ** .25
        impact, decay = np.full_like(price, np.nan), np.full_like(price, np.nan)
        h = cfg.horizon
        for t in range(h, len(price)-h):
            pre, post = slice(t-h, t), slice(t+1, t+h+1)
            if np.isfinite(ret[pre]).all() and np.isfinite(ret[post]).all():
                impact[t] = abs(ret[post].sum() - ret[pre].sum())
            if valid[pre].all() and valid[post].all():
                decay[t] = vol[post].sum() / vol[pre].sum()
        prepared.append((price, np.where(valid, vol, np.nan), score, impact, decay))
    return window_components(*[np.concatenate(x) for x in zip(*prepared)], cfg)


class TimedPool:
    def __init__(self, pool):
        self.pool, self.axis = pool, pool.axis
        self.seconds, self.calls = 0., 0

    def read(self, *args, **kwargs):
        t = time.perf_counter()
        result = self.pool.read(*args, **kwargs)
        self.seconds += time.perf_counter()-t
        self.calls += 1
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='Z:/')
    parser.add_argument('--date', default='2026-09-28')
    parser.add_argument('--stocks', type=int, default=64)
    parser.add_argument('--days', type=int, default=3)
    args = parser.parse_args()
    cfg = SmartMoneyConfig()
    with DataPool(args.root) as pool:
        end = pool.axis.date_position(args.date)
        if end+args.days > pool.axis.date_count:
            raise ValueError('测试日期超过数据轴')
        report = {'date': args.date, 'stocks': pool.axis.tick_count,
                  'original_subset_stocks': args.stocks, 'days': args.days}
        # 同一批真实数据、相同股票；旧版费用高，限制对照样本数。
        stocks = np.linspace(0, pool.axis.tick_count-1,
                             min(args.stocks, pool.axis.tick_count), dtype=int)
        reference = []
        old_kernel, new_kernel = 0., 0.
        t = time.perf_counter()
        for day in range(end, end+args.days):
            raw = [tuple(np.asarray(pool.read('m_essentials/'+field, d), float)
                         for field in ('close', 'volume')) for d in range(day-9, day+1)]
            kernel_start = time.perf_counter()
            reference.append([original_components([(c[:, i], v[:, i]) for c,v in raw], cfg)
                              ['minute_enhanced'] for i in stocks])
            old_kernel += time.perf_counter()-kernel_start
            kernel_start = time.perf_counter()
            new = [minute_components([(c[:, i], v[:, i]) for c,v in raw], cfg)
                   ['minute_enhanced'] for i in stocks]
            new_kernel += time.perf_counter()-kernel_start
            np.testing.assert_allclose(new, reference[-1], rtol=1e-12, atol=1e-12, equal_nan=True)
        report['original_subset_seconds'] = time.perf_counter()-t
        report['original_subset_seconds'] -= new_kernel
        report.update(old_subset_kernel_seconds=old_kernel, current_subset_kernel_seconds=new_kernel)
        timed = TimedPool(pool)
        factor = SmartMoney3(cfg, localdata=timed)
        actual, elapsed = [], []
        for day in range(end, end+args.days):
            t = time.perf_counter()
            actual.append(factor.calculate(day, cfg))
            elapsed.append(time.perf_counter()-t)
        actual, reference = np.asarray(actual)[:, stocks], np.asarray(reference)
        report.update(current_full_market_seconds=elapsed, read_seconds=timed.seconds,
                      read_calls=timed.calls, finite_comparisons=int(np.isfinite(reference).sum()),
                      max_abs_difference=float(np.nanmax(np.abs(actual-reference))),
                      matching_nan_masks=bool(np.array_equal(np.isnan(actual), np.isnan(reference))))
        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12, equal_nan=True)
        # 对同一预热交易日单独剖析，避免探针计时混入上面的正常运行结果。
        profiler = cProfile.Profile()
        profiler.runcall(factor.calculate, end+args.days-1, cfg)
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats('cumtime').print_stats(15)
        report['profile'] = stream.getvalue()
        out = Path('outputs/smart_money_3_benchmark.json')
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
