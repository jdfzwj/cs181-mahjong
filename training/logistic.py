"""拟合带 L2 正则的二分类或多分类逻辑回归。

优化器用有回溯步长的 L-BFGS，训练与预测只依赖 NumPy。
只用训练集计算标准化参数，正则强度由验证集选择。
"""

from __future__ import annotations

from collections import deque

import numpy as np

from decision.probability import Logistic


def fit(x: np.ndarray, y: np.ndarray, classes: int, l2: float, *, steps: int = 90) -> Logistic:
    if len(x) == 0 or set(y) != set(range(classes)) or l2 <= 0:
        raise ValueError("拟合需要每个类别都有样本，且正则强度为正")
    center = x.mean(axis=0, dtype=np.float64)
    n, d = x.shape
    # 大样本只保留一份标准化矩阵，避免多个完整的 float64 临时副本。
    block = 65536
    normalized = np.empty((n, d + 1), dtype=np.float32 if n > 1_000_000 else np.float64)
    squares = np.zeros(d)
    for i in range(0, n, block):
        part = x[i:i + block] - center
        squares += np.einsum("ij,ij->j", part, part)
        normalized[i:i + block, :-1] = part
    scale = np.sqrt(squares / n).clip(0.03)
    normalized[:, :-1] /= scale
    normalized[:, -1] = 1
    x = normalized
    target = np.eye(classes)[y]
    w = np.zeros((d + 1, classes))
    # 频率初始化截距，可减少稀有事件模型的训练轮数。
    w[-1] = np.log(target.mean(axis=0))

    def loss_grad(w):
        loss = 0.0
        grad = np.zeros_like(w)
        weights = w.astype(x.dtype, copy=False)
        for i in range(0, n, block):
            batch = x[i:i + block]
            z = batch @ weights
            z -= z.max(axis=1, keepdims=True)
            exp = np.exp(z)
            total = exp.sum(axis=1)
            loss += (np.log(total) - z[np.arange(len(batch)), y[i:i + block]]).sum(dtype=np.float64)
            exp /= total[:, None]
            exp -= target[i:i + block]
            grad += batch.T @ exp
        loss = loss / n + l2 * (w[:-1] ** 2).sum() / 2
        grad /= n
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
