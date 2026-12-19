"""模型无关的共享数值运算：矩阵分解、近端梯度迭代。"""
import numpy as np
from scipy.linalg import eigh


def symmetric_eigen(G):
    """共同 Gram 特征分解；修复 float32 累积产生的微小负特征值。"""
    ev, V = eigh(G, check_finite=False)
    if ev[0] < 0:
        shift = -ev[0]
        G.flat[::len(ev)+1] += shift
        ev += shift
    return ev, V


def soft_threshold(z, threshold):
    return np.sign(z) * np.maximum(np.abs(z) - threshold, 0)


def l1_kkt(w, grad, penalty):
    """通用 L1 近端问题的 KKT 残差。"""
    return np.where(w != 0, np.abs(grad + penalty*np.sign(w)),
                    np.maximum(np.abs(grad)-penalty, 0)).max()


def fista(gradient, prox, residual, L, initial, max_iter, tol):
    """通用 FISTA；目标函数梯度、近端映射及收敛条件由调用者提供。"""
    w = initial.copy()
    z = w.copy()
    momentum = 1.
    for i in range(max_iter):
        new = prox(z-gradient(z)/L, 1/L)
        if i % 10 == 0 or i == max_iter-1:
            if residual(new, gradient(new)) <= tol:
                return new, True
        m = (1+np.sqrt(1+4*momentum**2))/2
        if np.dot(z-new, new-w) > 0:
            z, momentum = new.copy(), 1.
        else:
            z, momentum = new+(momentum-1)/m*(new-w), m
        w = new
    return w, False
