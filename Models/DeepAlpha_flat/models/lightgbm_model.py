"""LightGBM：当日因子、L2 回归、日度等权验证选树。"""
from pathlib import Path
import numpy as np
import pandas as pd
from dataloader import PanelLoader


class LightGBM:
    warm_start = False  # 每个滚窗重新拟合，不跨窗累加树

    def __init__(self, dims, cfg):
        self.dim = dims['pv'] + dims['fund']
        self.params = dict(learning_rate=.05, num_leaves=31,
                           min_data_in_leaf=200, feature_fraction=.8,
                           num_threads=16, max_bin=63, force_col_wise=True,
                           verbosity=-1, seed=cfg.seed)
        self.params.update(cfg.lgb_params)
        self.rounds = self.params.pop('num_boost_round', 500)
        self.patience = self.params.pop('early_stopping_rounds', 30)
        self.params.update(objective='regression', metric='None', device_type='cpu')

    @staticmethod
    def features(batch):
        x = batch['x']
        return np.concatenate((x['pv'].numpy(), x['fund'].numpy()), axis=1)

    def collect(self, data, days, cfg, params, reference=None):
        """复用 PanelLoader，预分配连续矩阵，避免全量列表再拼接。"""
        import lightgbm as lgb
        counts = []
        for t in days:
            y = data.label[t, data.active[t]]
            y = y[np.isfinite(y)]
            counts.append(len(y) if len(y) >= 2 and
                          (cfg.loss != 'ccc' or y.max() != y.min()) else 0)
        counts = np.asarray(counts, dtype=np.int64)
        days, counts = days[counts > 0], counts[counts > 0]
        if not len(days):
            raise ValueError('LightGBM 没有有效截面标签')
        ptr = np.r_[0, counts.cumsum()]
        X = np.empty((ptr[-1], self.dim), np.float32)
        Y = np.empty(ptr[-1], np.float32)
        scale = cfg.loss_params.get('return_scale', 1.)
        print(f'LightGBM collect rows={len(Y):,} features={self.dim} raw_GiB={X.nbytes/2**30:.2f}', flush=True)
        for i, b in enumerate(PanelLoader(data, days, cfg, 'cpu')):
            y = b['y'].numpy()
            valid = np.isfinite(y)
            s = slice(ptr[i], ptr[i+1])
            X[s] = self.features(b)[valid]
            Y[s] = y[valid] * scale
        # 每日样本权重和相同；总体权重均值为 1。
        weight = np.repeat(counts.mean()/counts, counts).astype(np.float32)
        ds = lgb.Dataset(X, label=Y, weight=weight, reference=reference,
                         params=params, free_raw_data=True).construct()
        return ds, counts

    @staticmethod
    def evaluate(pred, y, counts, loss):
        """截面损失先按日计算，再等权平均。"""
        starts = np.r_[0, counts.cumsum()[:-1]]
        def mean(x):
            return np.add.reduceat(x, starts) / counts
        p, y = np.asarray(pred, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if loss == 'mse':
            return float(mean((p-y)**2).mean())
        if loss == 'mae':
            return float(mean(np.abs(p-y)).mean())
        pm, ym = mean(p), mean(y)
        cov = mean(p*y) - pm*ym
        den = mean(p*p) + mean(y*y) - 2*pm*ym
        return float((1-2*cov/np.maximum(den, 1e-8)).mean())

    def fit_window(self, data, splits, cfg, out):
        import lightgbm as lgb
        if cfg.loss not in ('ccc', 'mse', 'mae'):
            raise ValueError('LightGBM 支持 ccc、mse 或 mae 验证指标；训练目标固定为 L2')
        if set(cfg.loss_params) - {'return_scale'} or not np.isfinite(cfg.loss_params.get('return_scale', 1.)) or cfg.loss_params.get('return_scale', 1.) == 0:
            raise ValueError('LightGBM 仅支持非零有限 return_scale')
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        tr, va, te = splits
        train, nt = self.collect(data, tr, cfg, self.params)
        valid, nv = self.collect(data, va, cfg, self.params, reference=train)
        counts = {id(train): nt, id(valid): nv}
        def metric(pred, ds):
            return cfg.loss, self.evaluate(pred, ds.get_label(), counts[id(ds)], cfg.loss), False
        history = {}
        self.booster = lgb.train(
            self.params, train, num_boost_round=self.rounds,
            valid_sets=[train, valid], valid_names=['train', 'valid'], feval=metric,
            callbacks=[lgb.early_stopping(self.patience, first_metric_only=True),
                       lgb.record_evaluation(history), lgb.log_evaluation(10)])
        best = self.booster.best_iteration
        self.booster.save_model(str(out/'best_model.txt'), num_iteration=best)
        pd.DataFrame(dict(epoch=np.arange(1, len(history['valid'][cfg.loss])+1),
                          train_loss=history['train'][cfg.loss],
                          valid_loss=history['valid'][cfg.loss])).to_csv(out/'train_log.csv', index=False)
        # Test 只按 active 预测，不以未来标签筛选股票。
        alpha = np.full((len(te), len(data.ticks)), np.nan, np.float32)
        for i, b in enumerate(PanelLoader(data, te, cfg, 'cpu')):
            ids = b['ids'].numpy()
            if len(ids):
                alpha[i, ids] = self.booster.predict(self.features(b), num_iteration=best,
                                                     num_threads=self.params['num_threads'])
        summary = dict(best_epoch=best, valid_loss_best=self.booster.best_score['valid'][cfg.loss],
                       trees=best, train_objective='l2', valid_metric=cfg.loss)
        return summary, (te, alpha)
