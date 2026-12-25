"""训练候选的损失、误差和概率校准汇总。"""

from itertools import pairwise

import numpy as np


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


def calibration(y: np.ndarray, p: np.ndarray) -> list[dict]:
    edges = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01)
    out = []
    for lo, hi in pairwise(edges):
        mask = (p >= lo) & (p < hi)
        if np.any(mask):
            out.append({"lo": lo, "hi": min(1, hi), "n": int(mask.sum()),
                        "predicted": float(p[mask].mean()), "observed": float(y[mask].mean())})
    return out


def errors(y, prediction) -> dict:
    diff = prediction - y
    return {"n": len(y), "rmse": float(np.sqrt((diff ** 2).mean())),
            "mae": float(np.abs(diff).mean()), "bias": float(diff.mean())}
