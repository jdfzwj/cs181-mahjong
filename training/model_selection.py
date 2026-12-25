"""在固定验证分区比较线性模型和提升树，并导出独立于 sklearn 的推理权重。"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Ridge

from decision.predictors import load_predictor

from .logistic import fit, scores


def export_trees(model, classifier: bool) -> dict:
    feature, cuts, left, right, value = [], [], [], [], []
    roots = []
    depth = 1
    for stage in model._predictors:
        offsets = []
        for tree in stage:
            n = tree.nodes
            offset = len(left)
            offsets.append(offset)
            for i, nd in enumerate(n):
                leaf = bool(nd["is_leaf"])
                feature.append(0 if leaf else int(nd["feature_idx"]))
                cuts.append(float(nd["num_threshold"]))
                left.append(offset + (i if leaf else int(nd["left"])))
                right.append(offset + (i if leaf else int(nd["right"])))
                value.append(float(nd["value"]))
            depth = max(depth, int(max(n["depth"])))
        roots.append(offsets)
    return {"kind": "trees", "data": {
        "offset": model._baseline_prediction.ravel().tolist(), "feature": feature, "cut": cuts,
        "left": left, "right": right, "value": value, "roots": roots, "depth": depth,
        "classifier": classifier,
    }}


def classification(x, y, xv, yv, classes, *, iterations: int = 80, tree_sizes: tuple[int, ...] = (15, 31)):
    records = []
    labels, encoded = np.unique(y, return_inverse=True)
    if len(labels) < 2:
        raise ValueError("分类拟合至少需要两个有观测的结果")
    linear = fit(x, encoded, len(labels), 0.001)
    models = {"logistic": {"kind": "logistic", "data": linear.dump()}}
    for leaves in tree_sizes:
        model = HistGradientBoostingClassifier(
            max_iter=iterations, max_leaf_nodes=leaves, early_stopping=False, l2_regularization=4,
            min_samples_leaf=55, learning_rate=0.08, random_state=181,
        ).fit(x, encoded)
        exported = export_trees(model, True)
        n = min(300, len(xv))
        actual = load_predictor(exported, x.shape[1], len(labels)).predict(xv[:n])
        if not np.allclose(actual, model.predict_proba(xv[:n]), atol=3e-6):
            raise RuntimeError("提升树导出后未通过概率一致性检查")
        models[f"hist{leaves}"] = exported
    if len(labels) != classes:
        models = {name: {"kind": "projected", "data": {"labels": labels.tolist(), "predictor": predictor}}
                  for name, predictor in models.items()}
    for name, payload in models.items():
        prediction = predict_batches(load_predictor(payload, x.shape[1], classes), xv)
        records.append({"model": name, **scores(yv, prediction)})
    best = min(records, key=lambda row: row["log_loss"])["model"]
    return models[best], {"selected": best, "validation": records}, models


def regression(x, y, xv, yv, *, iterations: int = 130, tree_sizes: tuple[int, ...] = (15, 47)):
    center = x.mean(axis=0, dtype=np.float64)
    scale = x.std(axis=0, dtype=np.float64).clip(0.03)
    linear = Ridge(alpha=30).fit((x - center) / scale, y)
    models = {"ridge": {"kind": "linear", "data": {
        "center": center.tolist(), "scale": scale.tolist(), "coef": linear.coef_.tolist(), "bias": linear.intercept_,
    }}}
    for leaves in tree_sizes:
        model = HistGradientBoostingRegressor(
            max_iter=iterations, max_leaf_nodes=leaves, early_stopping=False, l2_regularization=6,
            min_samples_leaf=70, learning_rate=0.07, random_state=181,
        ).fit(x, y)
        exported = export_trees(model, False)
        n = min(300, len(xv))
        actual = load_predictor(exported, x.shape[1]).predict(xv[:n])
        if not np.allclose(actual, model.predict(xv[:n]), atol=6e-6):
            raise RuntimeError("提升树导出后未通过回归一致性检查")
        models[f"hist{leaves}"] = exported
    records = []
    for name, payload in models.items():
        prediction = predict_batches(load_predictor(payload, x.shape[1]), xv)
        records.append({"model": name, **errors(yv, prediction)})
    best = min(records, key=lambda row: row["rmse"])["model"]
    return models[best], {"selected": best, "validation": records}, models


def errors(y, prediction) -> dict:
    diff = prediction - y
    return {"n": len(y), "rmse": float(np.sqrt((diff ** 2).mean())),
            "mae": float(np.abs(diff).mean()), "bias": float(diff.mean())}


def predict_batches(model, x: np.ndarray, size: int = 384) -> np.ndarray:
    return np.concatenate([model.predict(x[i:i + size]) for i in range(0, len(x), size)])
