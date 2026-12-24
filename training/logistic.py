"""拟合带 L2 正则的二分类或多分类逻辑回归。

优化器用有回溯步长的 L-BFGS，训练与预测只依赖 NumPy。
只用训练集计算标准化参数，正则强度由验证集选择。
"""

from __future__ import annotations

from collections import deque

import numpy as np

from decision.probability import Logistic, softmax


def fit(x: np.ndarray, y: np.ndarray, classes: int, l2: float, *, steps: int = 90) -> Logistic:
    if len(x) == 0 or set(y) != set(range(classes)) or l2 <= 0:
        raise ValueError("拟合需要每个类别都有样本，且正则强度为正")
    center = x.mean(axis=0, dtype=np.float64)
    scale = x.std(axis=0, dtype=np.float64).clip(0.03)
    n, d = x.shape
    x = np.concatenate(((x - center) / scale, np.ones((n, 1))), axis=1)
    target = np.eye(classes)[y]
    w = np.zeros((d + 1, classes))
    # 频率初始化截距，可减少稀有事件模型的训练轮数。
    w[-1] = np.log(target.mean(axis=0))

    def loss_grad(w):
        z = x @ w
        m = z.max(axis=1)
        lse = m + np.log(np.exp(z - m[:, None]).sum(axis=1))
        loss = (lse - z[np.arange(n), y]).mean() + l2 * (w[:-1] ** 2).sum() / 2
        grad = x.T @ (softmax(z) - target) / n
        grad[:-1] += l2 * w[:-1]
        return loss, grad

    history = deque(maxlen=10)
    loss, grad = loss_grad(w)
    for _ in range(steps):
        if np.linalg.norm(grad) < 2e-5:
            break
        q = grad.copy()
        alphas = []
        for delta, diff, inv in reversed(history):
            alpha = inv * np.vdot(delta, q)
            alphas.append(alpha)
            q -= alpha * diff
        if history:
            delta, diff, inv = history[-1]
            q *= 1 / (inv * np.vdot(diff, diff))
        for (delta, diff, inv), alpha in zip(history, reversed(alphas), strict=True):
            q += delta * (alpha - inv * np.vdot(diff, q))
        slope = np.vdot(grad, q)
        if not np.isfinite(slope) or slope <= 0:
            q = grad
            slope = np.vdot(grad, grad)
            history.clear()
        step = 1.0
        for _ in range(20):
            next_w = w - step * q
            next_loss, next_grad = loss_grad(next_w)
            if next_loss <= loss - 1e-4 * step * slope:
                break
            step *= 0.5
        else:
            break
        delta, diff = next_w - w, next_grad - grad
        curv = np.vdot(delta, diff)
        if curv > 1e-12:
            history.append((delta, diff, 1 / curv))
        w, loss, grad = next_w, next_loss, next_grad
    return Logistic(center, scale, w)


def scores(y: np.ndarray, prob: np.ndarray) -> dict:
    if not len(y):
        return {"n": 0}
    rows = np.arange(len(y))
    brier = np.sum((prob - np.eye(prob.shape[1])[y]) ** 2, axis=1)
    if prob.shape[1] == 2:
        brier /= 2
    return {
        "n": len(y), "log_loss": float(-np.log(prob[rows, y].clip(1e-12)).mean()),
        "brier": float(brier.mean()),
    }


def select(train: np.ndarray, val: np.ndarray, classes: int, l2s: list[float]) -> tuple[Logistic, dict]:
    x, y = train[:, :-1], train[:, -1].astype(int)
    xv, yv = val[:, :-1], val[:, -1].astype(int)
    attempts = []
    best = None
    for l2 in l2s:
        model = fit(x, y, classes, l2)
        metrics = scores(yv, model.predict(xv))
        trials = {"l2": l2, **metrics}
        attempts.append(trials)
        if best is None or trials["log_loss"] < best[0]["log_loss"]:
            best = trials, model
    return best[1], {"selected_l2": best[0]["l2"], "validation": attempts}
