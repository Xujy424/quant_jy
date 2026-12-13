"""Lasso：日度等权 L2 + L1，基于充分统计量的坐标下降。"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from dataloader import PanelLoader


class Lasso:
    warm_start = False

    def __init__(self, dims, cfg):
        self.dim = dims['pv'] + dims['fund']
        self.ratios = np.geomspace(.5, .001, 12)
        self.max_iter, self.tol = 3000, 1e-6

    @staticmethod
    def features(batch):
        x = batch['x']
        return np.concatenate((x['pv'].numpy(), x['fund'].numpy()), axis=1).astype(np.float64, copy=False)

    def samples(self, data, days, cfg):
        for b in PanelLoader(data, days, cfg, 'cpu'):
            y = b['y'].numpy()
            m = np.isfinite(y)
            if m.sum() < 2:
                continue
            y = y[m].astype(np.float64)
            if cfg.loss == 'ccc' and y.max() == y.min():
                continue
            yield self.features(b)[m], y * cfg.loss_params.get('return_scale', 1.)

    def moments(self, data, days, cfg):
        """每个有效日期权重为1；保留截距，中心化只基于训练集。"""
        d = self.dim
        xx, xy = np.zeros((d, d)), np.zeros(d)
        xm, ym, n = np.zeros(d), 0., 0
        for x, y in self.samples(data, days, cfg):
            k = len(y)
            xx += (x.T @ x) / k
            xy += (x.T @ y) / k
            xm += x.mean(0)
            ym += y.mean()
            n += 1
            if n % 100 == 0:
                print(f'Lasso moments {n}/{len(days)}', flush=True)
        if not n:
            raise ValueError('Lasso 没有有效训练标签')
        xm, ym = xm/n, ym/n
        return xx/n - np.outer(xm, xm), xy/n - xm*ym, xm, ym

    def path(self, gram, cross):
        """求解 0.5*w'G*w-c'w+alpha*||w||_1；由强到弱正则热启动。"""
        diag = gram.diagonal()
        cols = np.flatnonzero(diag > 1e-12)
        amax = max(float(np.abs(cross[cols]).max()) if len(cols) else 0., 1e-12)
        alphas = amax*self.ratios
        w = np.zeros(self.dim)
        weights = []
        threshold = self.tol*amax
        for a in alphas:
            for it in range(self.max_iter):
                # 梯度残差每轮重算，避免累积浮点误差。
                r = cross - gram @ w
                for j in cols:
                    z = r[j] + diag[j]*w[j]
                    v = np.sign(z)*max(abs(z)-a, 0.)/diag[j]
                    delta = v-w[j]
                    if delta:
                        r -= delta*gram[:, j]
                        w[j] = v
                r = cross - gram @ w
                violation = np.where(w != 0, np.abs(r-a*np.sign(w)), np.maximum(np.abs(r)-a, 0.))
                if not len(cols) or violation[cols].max() <= threshold:
                    break
            else:
                warnings.warn(f'Lasso alpha={a:.6g} 未达到 KKT 收敛阈值', RuntimeWarning)
            weights.append(w.copy())
        return alphas, np.stack(weights, axis=1)

    def evaluate(self, data, days, cfg, weights, bias):
        """一次扫描数据，计算所有候选 alpha 的逐日等权验证损失。"""
        total, n = np.zeros(weights.shape[1]), 0
        for x, y in self.samples(data, days, cfg):
            p = x @ weights + bias
            if cfg.loss == 'mse':
                total += ((p-y[:, None])**2).mean(0)
            elif cfg.loss == 'mae':
                total += np.abs(p-y[:, None]).mean(0)
            else:
                pm, ym = p.mean(0), y.mean()
                pc, yc = p-pm, y-ym
                den = (pc**2).mean(0) + (yc**2).mean() + (pm-ym)**2
                total += 1-2*(pc*yc[:, None]).mean(0)/np.maximum(den, 1e-8)
            n += 1
        if not n:
            raise ValueError('Lasso 没有有效评价标签')
        return total/n

    def fit_window(self, data, splits, cfg, out):
        from threadpoolctl import threadpool_limits
        if cfg.loss not in ('ccc', 'mse', 'mae'):
            raise ValueError('Lasso 支持 ccc、mse 或 mae 选模；训练固定 L2+L1')
        if set(cfg.loss_params)-{'return_scale'} or not np.isfinite(cfg.loss_params.get('return_scale', 1.)) or cfg.loss_params.get('return_scale', 1.) == 0:
            raise ValueError('Lasso 仅支持非零有限 return_scale')
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        tr, va, te = splits
        with threadpool_limits(limits=8, user_api='blas'):
            gram, cross, xm, ym = self.moments(data, tr, cfg)
            alphas, weights = self.path(np.asfortranarray(gram), cross)
            bias = ym-xm @ weights
            valid = self.evaluate(data, va, cfg, weights, bias)
            train = self.evaluate(data, tr, cfg, weights, bias)
            best = int(np.argmin(valid))
            self.coef_, self.intercept_ = weights[:, best].copy(), float(bias[best])
            np.savez(out/'best_model.npz', coef=self.coef_, intercept=self.intercept_, alpha=alphas[best])
            log = pd.DataFrame(dict(epoch=np.arange(1,len(alphas)+1), alpha=alphas,
                                    train_loss=train, valid_loss=valid, nonzero=np.count_nonzero(weights,axis=0)))
            log.to_csv(out/'train_log.csv',index=False)
            print(log.to_string(index=False), flush=True)
            alpha = np.full((len(te),len(data.ticks)), np.nan, np.float32)
            for i,b in enumerate(PanelLoader(data,te,cfg,'cpu')):
                alpha[i,b['ids'].numpy()] = self.features(b) @ self.coef_ + self.intercept_
        summary = dict(best_epoch=best+1, valid_loss_best=float(valid[best]),
                       lasso_alpha=float(alphas[best]), nonzero=int(np.count_nonzero(self.coef_)),
                       train_objective='l2+l1', valid_metric=cfg.loss)
        return summary, (te, alpha)
