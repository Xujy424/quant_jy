"""滚动 LightGBM：每日等权 MSE，可选因果分组分箱缓存。"""
import os
from pathlib import Path
from itertools import chain
from functools import partial
from concurrent.futures import ProcessPoolExecutor, wait
from multiprocessing import get_context
from tempfile import TemporaryDirectory
from contextlib import nullcontext
import sys
from time import perf_counter
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from CalcAlpha.baseline.cal_weight.tree_weight.backbone import (
    collect_samples,
    label_stats,
    daily_metrics,
    run_tree,
    model_candidates,
    tuned_params, SharedSamples
)


def model_config(candidate):
    cfg = dict(candidate)
    rounds = int(cfg.pop('n_estimators'))

    if rounds < 1:
        raise ValueError('n_estimators 必须为正整数')

    cfg.setdefault('num_threads', cfg.pop('n_jobs', 4))
    cfg.setdefault('seed', cfg.pop('random_state', 0))
    cfg.update(metric='None', feature_pre_filter=False)
    if cfg.get('device_type', cfg.get('device', 'cpu')) == 'cpu' and not cfg.get('force_row_wise'):
        cfg.setdefault('force_col_wise', True)

    return cfg, rounds


def build_dataset(samples, cfg, reference=None):
    import lightgbm as lgb

    xs, y, _, weight = samples

    return lgb.Dataset(
        xs,
        label=y,
        weight=weight,
        params=cfg,
        reference=reference,
        free_raw_data=True
    ).construct()


class BinCache:
    """首窗训练集拟合分箱；组内所有样本在同一映射下编码一次。"""

    def __init__(self, cache, a, b, c, d, step, windows, train, cfg):
        import lightgbm as lgb

        self.anchor = a
        # 单卡 cache 已按组准备；多卡 mmap 包含全历史所需日。
        if isinstance(cache, SharedSamples):
            last = len(cache.ptr)-1
            windows = min(windows, (last-1-(d+c-b))//step+1)
        else:
            windows = min(windows, (max(cache)+1-d)//step+1)
        days = sorted({t+i*step for i in range(windows)
                       for t in chain(range(a,b), range(c,d))})
        xs, self.spans = [], {}
        n = 0
        for t in days:
            sample = cache[t]
            size = 0 if sample is None else len(sample[1])
            if size:
                xs.append(sample[0])
            self.spans[t] = (n, n+size)
            n += size
        if not 0 < n <= np.iinfo(np.int32).max:
            raise ValueError('分箱缓存的样本数无效或超过 LightGBM int32 上限')
        # 必须先完成首窗 reference，后续日期仅按其规则进行编码。
        reference = build_dataset(train, cfg)
        self.dataset = lgb.Dataset(
            xs, label=np.zeros(n, dtype=np.float32), reference=reference,
            params=cfg, free_raw_data=True
        ).construct()

    def subset(self, days, samples, cfg):
        """仅选择当前窗口行；标签/每日等权权重按原窗口重新设置。"""
        spans = [self.spans[t] for t in days]
        indices = np.concatenate([np.arange(a, b, dtype=np.int32) for a, b in spans])
        _, y, _, weight = samples
        if len(indices) != len(y):
            raise RuntimeError('分箱子集与当前窗口标签不匹配')
        ds = self.dataset.subset(indices.tolist(), params=cfg).construct()
        return ds.set_label(y).set_weight(weight)


def feval(pred, _, stats, metric):
    """LightGBM 评价接口，首个指标用于早停。"""
    scores = daily_metrics(pred, stats)
    order = (metric, 'ic' if metric == 'ccc' else 'ccc')

    return [(k, float(scores[k]), True) for k in order] + [
        ('pred_std', float(scores['pred_std']), False)
    ]


def fit_candidates(items, train_set, valid_set, stats, valid_metric,
                   early_stopping_rounds, refit):
    """同一分箱的一组模型；只保留最优结果，避免逐个序列化。"""
    import lightgbm as lgb

    eval_seconds = 0.

    def evaluate(pred, data):
        nonlocal eval_seconds
        mark = perf_counter()
        result = feval(pred, data, stats, valid_metric)
        eval_seconds += perf_counter()-mark
        return result

    best = None
    for i, candidate, cfg, rounds in items:
        mark = perf_counter()
        eval_seconds = 0.
        if early_stopping_rounds is None:
            model = lgb.train(cfg, train_set, num_boost_round=rounds,
                              keep_training_booster=True)
            model.add_valid(valid_set, 'valid')
            metrics = {r[1]: r[2] for r in model.eval_valid(feval=evaluate)}
        else:
            model = lgb.train(
                cfg, train_set, num_boost_round=rounds,
                valid_sets=[valid_set], valid_names=['valid'], feval=evaluate,
                keep_training_booster=True,
                callbacks=[lgb.early_stopping(early_stopping_rounds,
                           first_metric_only=True, verbose=False), lgb.log_evaluation(0)]
            )
            metrics = dict(model.best_score['valid'])
        print(f'  candidate={i+1}, train+valid={perf_counter()-mark:.2f}s, '
              f'feval={eval_seconds:.2f}s', flush=True)
        model.free_dataset()
        score = metrics[valid_metric]
        if np.isfinite(score) and (best is None or (score, -i) > best[:2]):
            rounds = model.best_iteration if model.best_iteration > 0 else rounds
            best = (score, -i, candidate, cfg, rounds, metrics,
                    None if refit else model)
    return best


def fit_binary(items, train_path, valid_path, stats, valid_metric,
               early_stopping_rounds, refit):
    """独立进程从同一分箱文件加载，不复制原始浮点 X、不重新分箱。"""
    import lightgbm as lgb

    cfg = items[0][2]
    train_set = lgb.Dataset(train_path, params=cfg).construct()
    valid_set = lgb.Dataset(valid_path, params=cfg, reference=train_set).construct()
    best = fit_candidates(items, train_set, valid_set, stats, valid_metric,
                          early_stopping_rounds, refit)
    if best is not None and not refit:
        best = (*best[:-1], best[-1].model_to_string(num_iteration=best[4]))
    return best

def print_tree_stats(model, rounds):
    """统计树的实际叶子数量、分裂增益分布及低增益贡献。"""
    trees = model.dump_model(num_iteration=rounds)['tree_info']
    leaves = np.array([tree['num_leaves'] for tree in trees])

    gains = []
    for tree in trees:
        stack = [tree['tree_structure']]
        while stack:
            node = stack.pop()
            if 'split_gain' in node:
                gains.append(node['split_gain'])
                stack.extend([node['left_child'], node['right_child']])

    if not gains:
        return

    g = np.asarray(gains)
    q = np.percentile(g, [10, 25, 50, 75, 90, 99])
    total = max(g.sum(), 1e-30)

    print(
        f'tree_stats: '
        f'leaves_mean={leaves.mean():.1f}, '
        f'leaves_max={leaves.max()}, '
        f'splits={g.size}, '
        f'gain_p10={q[0]:.6g}, '
        f'gain_p25={q[1]:.6g}, '
        f'gain_p50={q[2]:.6g}, '
        f'gain_p75={q[3]:.6g}, '
        f'gain_p90={q[4]:.6g}, '
        f'gain_p99={q[5]:.6g}, '
        f'low_gain25_share={g[g <= q[1]].sum() / total:.2%}, '
        f'low_gain50_share={g[g <= q[2]].sum() / total:.2%}',
        flush=True
    )


def fit_model(cache, a, b, c, d, candidates, refit,
              valid_metric, early_stopping_rounds, executor=None, candidate_workers=1,
              tree_stats=False, bin_cache_windows=1, test_days=21, bin_state=None):
    import lightgbm as lgb

    mark = perf_counter()
    train = collect_samples(cache, range(a, b))
    valid = collect_samples(cache, range(c, d))
    stats = label_stats(valid[2], valid[1])
    print(f'  collect={perf_counter()-mark:.2f}s', flush=True)

    # 相同分箱参数即使在网格中不相邻，也只构建一次 Dataset。
    groups = {}
    for i, candidate in enumerate(candidates):
        cfg, rounds = model_config(candidate)
        signature = repr(sorted(lgb.Dataset(None, params=cfg).get_params().items()))
        groups.setdefault(signature, []).append((i, candidate, cfg, rounds))

    bins = None
    if bin_cache_windows > 1:
        if len(groups) != 1 or executor is not None or bin_state is None:
            raise ValueError('增量分箱要求候选共用分箱参数、candidate_workers=1')
        anchor = a // (test_days*bin_cache_windows) * (test_days*bin_cache_windows)
        signature, items = next(iter(groups.items()))
        if bin_state.get('anchor') != anchor or bin_state.get('signature') != signature:
            if a != anchor:
                raise RuntimeError('分箱缓存必须从组首窗口开始')
            bin_state.clear()
            mark = perf_counter()
            bins = BinCache(cache, a, b, c, d, test_days, bin_cache_windows, train, items[0][2])
            bin_state.update(anchor=anchor, signature=signature, bins=bins)
            print(f'  bin_cache_build={perf_counter()-mark:.2f}s, anchor={anchor}', flush=True)
        else:
            bins = bin_state['bins']

    best = None
    for items in groups.values():
        cfg = items[0][2]
        mark = perf_counter()
        if bins is None:
            train_set = build_dataset(train, cfg)
            valid_set = build_dataset(valid, cfg, reference=train_set)
            print(f'  binning={perf_counter()-mark:.2f}s', flush=True)
        else:
            train_set = bins.subset(range(a,b), train, cfg)
            valid_set = bins.subset(range(c,d), valid, cfg)
            print(f'  bin_cache_subset={perf_counter()-mark:.2f}s', flush=True)
        if executor is not None and len(items) > 1:
            # 各进程独立 Booster，避免 OpenMP fork 死锁及 Dataset 并发修改。
            # 每个进程一批候选，分箱文件只加载一次；临时文件随当前组释放。
            with TemporaryDirectory(prefix='lgbm_bins_') as folder:
                train_path = str(Path(folder) / 'train.bin')
                valid_path = str(Path(folder) / 'valid.bin')
                train_set.save_binary(train_path)
                valid_set.save_binary(valid_path)
                del train_set, valid_set
                jobs = [executor.submit(fit_binary, items[j::candidate_workers],
                        train_path, valid_path, stats, valid_metric,
                        early_stopping_rounds, refit)
                        for j in range(min(candidate_workers, len(items)))]
                # 先等待所有任务退出，再删除二进制文件（错误时也一样）。
                wait(jobs)
                results = [job.result() for job in jobs]
        else:
            results = [fit_candidates(items, train_set, valid_set, stats,
                         valid_metric, early_stopping_rounds, refit)]
            del train_set, valid_set
        for result in results:
            if result is not None and (best is None or result[:2] > best[:2]):
                best = result

    if best is None:
        raise RuntimeError('没有有效的 LightGBM 验证结果')
    _, _, chosen, cfg, rounds, metrics, model = best
    del train, valid, best
    if refit:
        mark = perf_counter()
        merged = collect_samples(cache, chain(range(a, b), range(c, d)))
        merged_set = (build_dataset(merged, cfg) if bins is None else
                      bins.subset(chain(range(a,b), range(c,d)), merged, cfg))
        del merged
        refit_bin = perf_counter()-mark
        mark = perf_counter()
        model = lgb.train(cfg, merged_set, num_boost_round=rounds, keep_training_booster=True)
        model.free_dataset()
        del merged_set
        print(f'  refit_collect+bin={refit_bin:.2f}s, '
              f'refit_train={perf_counter()-mark:.2f}s', flush=True)
    elif isinstance(model, str):
        model = lgb.Booster(model_str=model)

    if tree_stats:
        print_tree_stats(model, rounds)

    gain = model.feature_importance(importance_type='gain', iteration=rounds)
    predict = partial(model.predict, num_threads=cfg['num_threads'], num_iteration=rounds)
    if bins is not None:
        chosen = dict(chosen, bin_cache_windows=bin_cache_windows, bin_anchor=bins.anchor)
    return predict, gain, chosen, rounds, metrics, tuned_params(candidates, chosen)


def calculate_weight(
        source=None, data_root=None,
        train_days=504, valid_days=42, test_days=21,
        lag=1, min_N_coverage=.1, winsor=(.01, .99),
        params=None, param_grid=None,
        refit=True,
        name='sjk_lightgbm',
        valid_metric='ccc',
        early_stopping_rounds=10,
        output_dir='.', prepare_workers=4, candidate_workers=1,
        gpu_devices=None, cache_dir=None, tree_stats=False, bin_cache_windows=1
    ):

    base = dict(
        objective='regression',

        # Boosting
        n_estimators=300,        # 最大迭代轮数，多少棵树
        learning_rate=.05,       # 每棵树的缩减系数

        # 树结构
        num_leaves=50,           # 单颗树有多少叶子复杂度
        max_depth=-1,            # 限制树的最大深度
        min_child_samples=100,   # 叶子节点最小样本数
        min_split_gain=0.,       # 最小分裂增益

        # 正则化 
        reg_alpha=0.,         # L1正则化
        reg_lambda=1.,        # L2正则化

        # 特征及样本采样
        feature_fraction=.7,  # 特征子采样比例
        bagging_fraction=1.,  # 样本子采样比例
        bagging_freq=0,       # 样本子采样频率

        # 分箱
        max_bin=63,           # 分箱精度与计算速度

        # 工程参数
        n_jobs=32,
        random_state=0,
        verbosity=-1
    )

    candidates = model_candidates(
        base,
        params,
        param_grid,
        [dict(num_leaves=k) for k in (31, 50, 72)]
    )

    # 多 GPU 使用物理卡号隔离进程，进程内统一为逻辑设备 0。
    if gpu_devices is not None:
        gpu_devices = tuple(str(d) for d in gpu_devices)
        if len(gpu_devices) < 2 or len(set(gpu_devices)) != len(gpu_devices):
            raise ValueError('gpu_devices 仅用于多卡，至少指定两张不同的 GPU')
        if candidate_workers != 1 or any(
                c.get('device_type', c.get('device', 'cpu')) != 'cuda' for c in candidates):
            raise ValueError('多卡窗口并行要求 CUDA 模型且 candidate_workers=1')
        candidates = [dict(c, gpu_device_id=0) for c in candidates]

    if not isinstance(bin_cache_windows, int) or bin_cache_windows < 1:
        raise ValueError('bin_cache_windows 必须为正整数')
    if bin_cache_windows > 1 and candidate_workers != 1:
        raise ValueError('增量分箱要求 candidate_workers=1')
    if candidate_workers < 1:
        raise ValueError('candidate_workers 必须为正整数')
    if candidate_workers > 1 and any(
            c.get('device_type', c.get('device', 'cpu')) != 'cpu' for c in candidates):
        raise ValueError('候选模型进程并行只支持 CPU')
    workers = min(candidate_workers, len(candidates))
    executor = (ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'))
                if workers > 1 else nullcontext(None))
    # 一个进程池复用整个滚动回测，不在每个窗口反复启动进程。
    with executor as pool:
        fit = partial(fit_model, candidates=candidates, refit=refit,
                      valid_metric=valid_metric, early_stopping_rounds=early_stopping_rounds,
                      executor=pool, candidate_workers=workers, tree_stats=tree_stats,
                      bin_cache_windows=bin_cache_windows, test_days=test_days, bin_state={})
        return run_tree(fit, source, data_root, train_days, valid_days, test_days,
                        lag, min_N_coverage, winsor, name, valid_metric, refit,
                        output_dir, prepare_workers, gpu_devices, cache_dir, bin_cache_windows)


if __name__ == '__main__':
    # 单卡：外部环境优先；默认保留原 GPU 4。
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '4')
    calculate_weight(
        candidate_workers=1,
        bin_cache_windows=4,  # 1 = 原独立分箱；4 = 每四个窗口共用首窗分箱
        name='sjk_lightgbm_cache',  # 独立输出，避免覆盖原独立分箱因子
        # 多卡独立窗口（使用空闲物理卡号、本地高速磁盘）：
        # gpu_devices=(2, 3, 4),
        # cache_dir='/path/to/local_ssd',
        early_stopping_rounds=20,
        params=dict(
            device_type='cuda',
            gpu_device_id=0,
            feature_fraction=1,
            bagging_fraction=1
        ),
        param_grid=[
            dict(
                num_leaves=512,
                min_child_samples=500,
                min_split_gain=0,
                learning_rate=0.01,
                n_estimators=500
            )
        ]
    )