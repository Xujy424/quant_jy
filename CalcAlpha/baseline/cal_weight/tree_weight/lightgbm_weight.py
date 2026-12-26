"""滚动 LightGBM：每日等权 CCC/IC/MSE/MAE，窗口内共享分箱，可选早停。"""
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
    collect_window,
    window_features,
    select_features,
    label_stats,
    daily_metrics,
    run_tree,
    model_candidates,
    tuned_params
)


def objective_candidates(base, params, param_grid, default_grid, valid_metric=None):
    """统一训练目标别名，并保证训练和验证损失一致。"""
    candidates = model_candidates(base, params, param_grid, default_grid)
    aliases = {'mse': 'regression', 'mae': 'regression_l1'}
    for candidate in candidates:
        objective = candidate['objective']
        candidate['objective'] = aliases.get(objective, objective)
    objectives = {candidate['objective'] for candidate in candidates}
    if len(objectives) != 1:
        raise ValueError('同一次参数搜索应使用同一种训练损失')
    objective = next(iter(objectives))
    metric = {'ccc': 'ccc', 'ic': 'ic', 'regression': 'mse', 'regression_l1': 'mae'}.get(objective)
    if metric is None:
        raise ValueError('objective 必须为 ccc、ic、mse 或 mae')
    if valid_metric is not None and valid_metric != metric:
        raise ValueError(f'valid_metric 应与 objective 一致：{metric}')
    return candidates, metric


def model_config(candidate):
    cfg = dict(candidate)
    rounds = int(cfg.pop('n_estimators'))

    if rounds < 1:
        raise ValueError('n_estimators 必须为正整数')

    cfg.setdefault('num_threads', cfg.pop('n_jobs', 4))
    cfg.setdefault('seed', cfg.pop('random_state', 0))
    # Dataset/Booster 底层不识别自定义目标；训练时替换为 callable。
    if cfg.get('objective') in CUSTOM_OBJECTIVES:
        cfg['objective'] = 'none'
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


def metric_results(scores, metric):
    """首个指标用于早停；MSE/MAE 越小越好，CCC/IC 越大越好。"""
    order = (metric, *(k for k in ('ccc', 'ic') if k != metric), 'pred_std')
    return [(k, float(scores[k]), k in ('ccc', 'ic')) for k in order]


# 平滑 IC 的方差，预测和标签为零方差时也有定义。
IC_VAR_EPS = 1e-6


def ic_from_moments(cov, vp, vy):
    """训练与验证共用的平滑 Pearson IC。"""
    return cov / np.sqrt((vp + IC_VAR_EPS) * (vy + IC_VAR_EPS))


def feval(pred, _, stats, metric):
    """验证损失与训练目标一致，同时保留日均 CCC/IC 监控。"""
    scores = daily_metrics(pred, stats)
    if metric == 'ic':
        starts, counts, y, my, vy, _ = stats
        p = np.asarray(pred, dtype=np.float64)
        mp = np.add.reduceat(p, starts) / counts
        vp = np.maximum(np.add.reduceat(p*p, starts) / counts - mp**2, 0.)
        cov = np.add.reduceat(p*y, starts) / counts - mp*my
        scores['ic'] = np.clip(ic_from_moments(cov, vp, vy), -1., 1.).mean()
    elif metric in ('mse', 'mae'):
        starts, counts, y = stats[:3]
        error = np.asarray(pred, dtype=np.float64) - y
        if metric == 'mse':
            np.square(error, out=error)
        else:
            np.abs(error, out=error)
        scores[metric] = (np.add.reduceat(error, starts) / counts).mean()
    return metric_results(scores, metric)


def ccc_objective(counts, y, extra=None):
    """每日等权 CCC 精确梯度；使用正对角曲率近似，不使用 MSE 梯度。

    extra 为联合残差模式的 (线性预测 p, 原标签 y)，树预测 q，
    则对 p+q 计算 CCC 梯度。独立模式直接对 q 和残差标签计算。
    """
    base = None
    if extra is not None:
        base, y = extra.T
    starts, counts, y, mean, var, _ = label_stats(counts, y)
    mean_rows = np.repeat(mean, counts)
    yc = y - mean_rows
    # 将平均日损失整体乘以 N，避免梯度规模过小；每日权重仅计入一次。
    scale = 2. * counts.mean() / counts

    def objective(pred, _):
        delta = np.asarray(pred, dtype=np.float64) - mean_rows
        if base is not None:
            delta += base
        # D = E[(p-mu_y)^2] + Var(y)，避免方差相减的数值消减。
        den = np.add.reduceat(delta * delta, starts) / counts + var + 1e-12
        rho = 2. * np.add.reduceat(delta * yc, starts) / counts / den
        hess = np.repeat(scale / den, counts)
        delta *= np.repeat(rho, counts)
        delta -= yc
        delta *= hess
        return delta.astype(np.float32), hess.astype(np.float32)

    return objective


def ic_objective(counts, y, extra=None):
    """每日等权 1-IC 的精确平滑梯度及正对角曲率近似。"""
    base = None
    if extra is not None:
        base, y = extra.T
    starts, counts, y, mean, var, _ = label_stats(counts, y)
    yc = y - np.repeat(mean, counts)
    sy = np.sqrt(var + IC_VAR_EPS)
    scale = counts.mean() / counts
    inv_sy = np.repeat(1. / sy, counts)

    def objective(pred, _):
        pc = np.array(pred, dtype=np.float64, copy=True)
        if base is not None:
            pc += base
        pc -= np.repeat(np.add.reduceat(pc, starts) / counts, counts)
        vp = np.add.reduceat(pc*pc, starts) / counts + IC_VAR_EPS
        cov = np.add.reduceat(pc*yc, starts) / counts
        # g = w/(sqrt(vp)*sy) * (cov/vp * pc - yc)
        hess = np.repeat(scale / np.sqrt(vp), counts)
        pc *= np.repeat(cov / vp, counts)
        pc -= yc
        pc *= inv_sy
        pc *= hess
        return pc.astype(np.float32), hess.astype(np.float32)

    return objective


CUSTOM_OBJECTIVES = {'ccc': ccc_objective, 'ic': ic_objective}


def fit_candidates(items, train_set, valid_set, stats, valid_metric,
                   early_stopping_rounds, refit, train_counts, evaluate_fn=None, train_extra=None):
    """同一分箱的一组模型；只保留最优结果，避免逐个序列化。"""
    import lightgbm as lgb

    eval_seconds = 0.

    def evaluate(pred, data):
        nonlocal eval_seconds
        mark = perf_counter()
        result = (feval(pred, data, stats, valid_metric) if evaluate_fn is None
                  else evaluate_fn(pred, data))
        eval_seconds += perf_counter()-mark
        return result

    factory = CUSTOM_OBJECTIVES.get(items[0][1]['objective'])
    objective = factory(train_counts, train_set.get_label(), train_extra) if factory is not None else None
    best = None
    for i, candidate, cfg, rounds in items:
        train_cfg = (dict(cfg, objective=objective)
                     if candidate['objective'] in CUSTOM_OBJECTIVES else cfg)
        mark = perf_counter()
        eval_seconds = 0.
        if early_stopping_rounds is None:
            model = lgb.train(train_cfg, train_set, num_boost_round=rounds,
                              keep_training_booster=True)
            model.add_valid(valid_set, 'valid')
            metrics = {r[1]: r[2] for r in model.eval_valid(feval=evaluate)}
        else:
            model = lgb.train(
                train_cfg, train_set, num_boost_round=rounds,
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
        if valid_metric in ('mse', 'mae'):
            score = -score
        if np.isfinite(score) and (best is None or (score, -i) > best[:2]):
            rounds = model.best_iteration if model.best_iteration > 0 else rounds
            best = (score, -i, candidate, cfg, rounds, metrics,
                    None if refit else model)
    return best


def fit_binary(items, train_path, valid_path, stats, valid_metric,
               early_stopping_rounds, refit, train_counts):
    """独立进程从同一分箱文件加载，不复制原始浮点 X、不重新分箱。"""
    import lightgbm as lgb

    cfg = items[0][2]
    train_set = lgb.Dataset(train_path, params=cfg).construct()
    valid_set = lgb.Dataset(valid_path, params=cfg, reference=train_set).construct()
    best = fit_candidates(items, train_set, valid_set, stats, valid_metric,
                          early_stopping_rounds, refit, train_counts)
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
              tree_stats=False, *, evaluate_fn=None, skip_final=None, groups=None,
              fused_objective=False, min_cov=.1):
    """默认评价路径不变；自定义评价共用训练、分箱和 Refit。"""
    import lightgbm as lgb

    mark = perf_counter()
    if evaluate_fn is None:
        train = collect_samples(cache, range(a, b))
        valid = collect_samples(cache, range(c, d))
        stats = label_stats(valid[2], valid[1])
    else:
        train = collect_window(cache, a, b)
        valid = collect_window(cache, c, d)
        stats = None
    feature_indices = window_features(train[0], min_cov)
    train = select_features(train, feature_indices)
    valid = select_features(valid, feature_indices)
    fused_custom = fused_objective and candidates[0]['objective'] in CUSTOM_OBJECTIVES
    train_extra = cache.extra[cache.ptr[a]:cache.ptr[b]] if fused_custom else None
    print(f'  collect={perf_counter()-mark:.2f}s', flush=True)

    # 相同分箱参数即使在网格中不相邻，也只构建一次 Dataset。
    groups = {} if groups is None else groups
    if not groups:
        for i, candidate in enumerate(candidates):
            cfg, rounds = model_config(candidate)
            signature = repr(sorted(lgb.Dataset(None, params=cfg).get_params().items()))
            groups.setdefault(signature, []).append((i, candidate, cfg, rounds))

    best = None
    for items in groups.values():
        cfg = items[0][2]
        mark = perf_counter()
        train_set = build_dataset(train, cfg)
        valid_set = build_dataset(valid, cfg, reference=train_set)
        print(f'  binning={perf_counter()-mark:.2f}s', flush=True)
        if executor is not None and len(items) > 1 and evaluate_fn is None and not fused_custom:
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
                        early_stopping_rounds, refit, train[2])
                        for j in range(min(candidate_workers, len(items)))]
                # 先等待所有任务退出，再删除二进制文件（错误时也一样）。
                wait(jobs)
                results = [job.result() for job in jobs]
        else:
            results = [fit_candidates(items, train_set, valid_set, stats,
                         valid_metric, early_stopping_rounds, refit, train[2],
                         evaluate_fn, train_extra)]
            del train_set, valid_set
        for result in results:
            if result is not None and (best is None or result[:2] > best[:2]):
                best = result

    if best is None:
        raise RuntimeError('没有有效的 LightGBM 验证结果')
    _, _, chosen, cfg, rounds, metrics, model = best
    tuned = tuned_params(candidates, chosen)
    loss = 1. - metrics[valid_metric] if valid_metric in ('ccc', 'ic') else metrics[valid_metric]
    chosen = dict(chosen, validation_loss=float(loss))
    tuned = dict(tuned, validation_loss=float(loss))
    if skip_final is not None and skip_final(metrics):
        return None, np.zeros(train[0][0].shape[1]), chosen, rounds, metrics, tuned
    del train, valid, best
    if refit:
        mark = perf_counter()
        merged = collect_samples(cache, chain(range(a, b), range(c, d)))
        merged = select_features(merged, feature_indices)
        merged_set = build_dataset(merged, cfg)
        train_cfg = cfg
        factory = CUSTOM_OBJECTIVES.get(chosen['objective'])
        if factory is not None:
            extra = (np.concatenate((cache.extra[cache.ptr[a]:cache.ptr[b]],
                                     cache.extra[cache.ptr[c]:cache.ptr[d]]))
                     if fused_custom else None)
            train_cfg = dict(cfg, objective=factory(merged[2], merged_set.get_label(), extra))
        del merged
        refit_bin = perf_counter()-mark
        mark = perf_counter()
        model = lgb.train(train_cfg, merged_set, num_boost_round=rounds, keep_training_booster=True)
        model.free_dataset()
        del merged_set
        print(f'  refit_collect+bin={refit_bin:.2f}s, '
              f'refit_train={perf_counter()-mark:.2f}s', flush=True)
    elif isinstance(model, str):
        model = lgb.Booster(model_str=model)

    if tree_stats:
        print_tree_stats(model, rounds)

    gain = np.zeros(cache.x.shape[1] if hasattr(cache, 'x') else cache[a][0].shape[1])
    gain[feature_indices] = model.feature_importance(importance_type='gain', iteration=rounds)
    predict = partial(model.predict, num_threads=cfg['num_threads'], num_iteration=rounds)
    predict.feature_indices = feature_indices
    return predict, gain, chosen, rounds, metrics, tuned


def calculate_weight(
        source=None, data_root=None,
        train_days=504, valid_days=42, test_days=21,
        lag=1, min_N_coverage=.1, winsor=(.01, .99),
        params=None, param_grid=None,
        refit=True,
        name='sjk_lightgbm',
        valid_metric=None,
        early_stopping_rounds=10,
        output_dir='.', prepare_workers=4, candidate_workers=1,
        gpu_devices=None, cache_dir=None, tree_stats=False, *, label_variant='zscore'
    ):

    base = dict(
        objective='ccc',          # 'ccc' / 'ic' / 'mse' / 'mae'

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

    candidates, valid_metric = objective_candidates(
        base,
        params,
        param_grid,
        [dict(num_leaves=k) for k in (31, 50, 72)],
        valid_metric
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
                      min_cov=min_N_coverage)
        return run_tree(fit, source, data_root, train_days, valid_days, test_days,
                        lag, min_N_coverage, winsor, name, valid_metric, refit,
                        output_dir, prepare_workers, gpu_devices, cache_dir,
                        label_variant=label_variant)


if __name__ == '__main__':
    # 单卡：外部环境优先；默认保留原 GPU 4。
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '4')
    calculate_weight(
        label_variant='yeojohnson',  # zscore / yeojohnson
        candidate_workers=1,
        name='sjk_lightgbm',  # 原入口输出名称
        valid_metric=None,       # 默认跟随 objective；也可显式传入同名指标
        # 多卡独立窗口（使用空闲物理卡号、本地高速磁盘）：
        gpu_devices=(0,1,2,3,4,5,6,7),
        cache_dir='/dev/shm',
        early_stopping_rounds=20,
        params=dict(
            objective='ccc',     # 训练损失：'ccc' / 'ic' / 'mse' / 'mae'
            device_type='cuda',
            gpu_device_id=0,
            n_jobs=12,
            feature_fraction=1,
            bagging_fraction=1
        ),
        param_grid=[
            dict(
                num_leaves=k,
                min_child_samples=n,
                min_split_gain=0,
                learning_rate=0.1,
                n_estimators=1000
            )
            for k in (8,16,32,64)
            for n in (50,100,500,1000)
        ]
    )
