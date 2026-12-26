"""按整场切分的磁盘批次训练。提升树分批拟合，按训练行数加权集成。"""

import numpy as np

from decision.predictors import load_predictor
from decision.actions import ACTION_COLUMNS, TOP3_ACTION_COLUMNS
from decision.payment import PAYMENT_COLUMNS, PAYMENT_VALUES
from decision.value import RANK_UTILITY

from .metrics import calibration, errors, scores


def read(path, name):
    with np.load(path) as data:
        if name in ("tenpai", "rank"):
            m = data[name]
            return m[:, :-1], m[:, -1].astype(int)
        if name == "ron":
            m = data["danger"]
            if not path.name.startswith("train"):
                m = m[m[:, -2] == 1]
            return m[:, :-2], m[:, -1].astype(int)
        if name == "action":
            m = data["top3_action"]
            start = len(TOP3_ACTION_COLUMNS) - len(ACTION_COLUMNS)
            return m[:, start:-2], m[:, -1].astype(int)
        if name == "top3_action":
            m = data[name]
            return m[:, :-2], m[:, -1].astype(int)
        if name == "pay":
            m = data["pay"]
            values = {value: index for index, value in enumerate(PAYMENT_VALUES)}
            labels = np.asarray([values[int(amount)] for amount in m[:, -1]], dtype=int)
            return m[:, :len(PAYMENT_COLUMNS)], labels
    with np.load(path.parent / "targets" / path.name) as data:
        return data["x"], data[name]


def grouped_read(path, name):
    with np.load(path) as data:
        rows = data["top3_action"]
        start = len(TOP3_ACTION_COLUMNS) - len(ACTION_COLUMNS)
        features = rows[:, :-2] if name == "top3_action" else rows[:, start:-2]
        return features, rows[:, -2].astype(np.int64), rows[:, -1].astype(np.int8)


def grouped_blocks(paths, name, size):
    """按决策组流式读取候选，组内候选不会跨批次拆开。"""
    rows, groups, labels, count, group_offset = [], [], [], 0, 0
    for path in paths:
        x, group, y = grouped_read(path, name)
        if not len(x):
            continue
        group = group + group_offset
        group_offset = int(group.max()) + 1
        rows.append(x)
        groups.append(group)
        labels.append(y)
        count += len(x)
        if count >= size:
            yield np.concatenate(rows), np.concatenate(groups), np.concatenate(labels)
            rows, groups, labels, count = [], [], [], 0
    if count:
        yield np.concatenate(rows), np.concatenate(groups), np.concatenate(labels)


def measure_choices(paths, name, model, classes, top_k=3):
    """评估合法候选集合上的归一化交叉熵、Top-k 命中率和实际动作准确率。"""
    loss = hits = correct = decisions = 0
    for path in paths:
        x, groups, labels = grouped_read(path, name)
        if not len(x):
            continue
        scores = np.log(np.clip(model.predict(x)[:, 1], 1e-12, 1.0))
        boundaries = np.flatnonzero(np.diff(groups)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(groups)]))
        for start, end in zip(starts, ends, strict=True):
            chosen = np.flatnonzero(labels[start:end])
            if len(chosen) != 1:
                raise ValueError(
                    f"动作组应恰有一个真实选择 path={path.name} group={groups[start]}"
                )
            local = scores[start:end]
            local -= local.max()
            probability = np.exp(local)
            probability /= probability.sum()
            target = int(chosen[0])
            loss -= np.log(max(float(probability[target]), 1e-12))
            order = np.argsort(-probability)
            hits += target in order[:top_k]
            correct += int(order[0] == target)
            decisions += 1
    if decisions == 0:
        raise ValueError(f"{name} 没有合法动作决策组")
    return {
        "choice_log_loss": float(loss / decisions),
        "top3_hit_rate": float(hits / decisions),
        "choice_accuracy": float(correct / decisions),
        "decisions": decisions,
    }


def measure_relu_choices(paths, record, top_k=3):
    """在每个合法候选组内评估序列化 ReLU 排序器。"""
    from opponents.top3 import ReLUActionModel

    model = ReLUActionModel.load(record)
    loss = hits = correct = decisions = 0
    for path in paths:
        x, groups, labels = grouped_read(path, "top3_action")
        if not len(x):
            continue
        boundaries = np.flatnonzero(np.diff(groups)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(groups)]))
        for start, end in zip(starts, ends, strict=True):
            chosen = np.flatnonzero(labels[start:end])
            if len(chosen) != 1:
                raise ValueError(
                    f"动作组应恰有一个真实选择 path={path.name} group={groups[start]}"
                )
            scores = model.scores(x[start:end])
            scores -= scores.max()
            probabilities = np.exp(np.clip(scores, -60, 0))
            probabilities /= probabilities.sum()
            target = int(chosen[0])
            order = np.argsort(-probabilities)
            loss -= np.log(max(float(probabilities[target]), 1e-12))
            hits += target in order[:top_k]
            correct += int(order[0] == target)
            decisions += 1
    if not decisions:
        raise ValueError("Top3 全动作留出集没有决策组")
    return {
        "choice_log_loss": float(loss / decisions),
        "top3_hit_rate": float(hits / decisions),
        "choice_accuracy": float(correct / decisions),
        "decisions": decisions,
    }


def targets(path, ready, rank):
    with np.load(path) as data:
        rows, t, r = data["leaf"], data["tenpai"], data["rank"]
        x = rows[:, :-3].copy()
        indices = x[:, -3:].astype(int)
        p = np.ones(len(t) + 1)
        p[:-1] = ready.predict(t[:, :-1])[:, 1]
        x[:, -3:] = p[indices]
        following = rows[:, -2].astype(int)
        continuing = following >= 0
        label = rows[:, -1].copy()
        value = rank.predict(r[:, :-1]) @ RANK_UTILITY
        label[continuing] = value[following[continuing]]
        dest = path.parent / "targets" / path.name
        dest.parent.mkdir(exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, x=x, points=rows[:, -3], value=label, event=data["events"][:, 6].astype(int))
        tmp.replace(dest)


def blocks(paths, name, size):
    rows, labels, n = [], [], 0
    for path in paths:
        x, y = read(path, name)
        rows.append(x)
        labels.append(y)
        n += len(x)
        if n >= size:
            yield np.concatenate(rows), np.concatenate(labels)
            rows, labels, n = [], [], 0
    if n:
        yield np.concatenate(rows), np.concatenate(labels)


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


def train(paths, name, classes, *, rounds, block_size):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    trees, counts = [], []
    gram = rhs = None
    # 分类采用小批量 Adam 优化带 L2 的多项 Logistic，标准化参数仅来自训练集。
    for path in paths:
        x, y = read(path, name)
        if gram is None:
            d = x.shape[1]
            gram = np.zeros((d + 1, d + 1))
            rhs = np.zeros(d + 1)
        precise = x.astype(np.float64)
        gram[:-1, :-1] += precise.T @ precise
        gram[:-1, -1] += x.sum(axis=0, dtype=float)
        gram[-1, -1] += len(x)
        if classes is None:
            rhs[:-1] += precise.T @ y
            rhs[-1] += y.sum(dtype=float)
    n = gram[-1, -1]
    center = gram[:-1, -1] / n
    cov = gram[:-1, :-1] - n * np.outer(center, center)
    scale = np.sqrt(np.maximum(np.diag(cov) / n, 0)).clip(0.03)
    base = {"center": center.tolist(), "scale": scale.tolist()}
    if classes is None:
        coef = np.linalg.solve(cov + np.diag(30 * scale**2), rhs[:-1] - center * rhs[-1])
        linear = dict(kind="linear", data=dict(base, coef=(coef * scale).tolist(), bias=float(rhs[-1] / n)))
    else:
        weights = np.zeros((d + 1, classes), dtype=np.float32)
        m, v, step = 0., 0., 0
        rng = np.random.default_rng(181)
        for epoch, lr in enumerate((0.015, 0.004, 0.001)):
            for i in rng.permutation(len(paths)):
                x, y = read(paths[i], name)
                z = np.empty((len(x), d + 1), dtype="f4")
                z[:, :-1] = (x - center) / scale
                z[:, -1] = 1
                for start in range(0, len(x), 4096):
                    b = z[start:start+4096]
                    logits = b @ weights
                    logits -= logits.max(axis=1, keepdims=True)
                    np.exp(logits, out=logits)
                    logits /= logits.sum(axis=1, keepdims=True)
                    logits[np.arange(len(b)), y[start:start+4096]] -= 1
                    grad = b.T @ logits / len(b)
                    grad[:-1] += 0.001 * weights[:-1]
                    step += 1
                    m = 0.9 * m + 0.1 * grad
                    v = 0.999 * v + 0.001 * grad**2
                    weights -= lr * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-7)
            print(name, "logistic", epoch + 1, flush=True)
        linear = dict(kind="logistic", data=dict(base, coef=weights.tolist()))
    for x, y in blocks(paths, name, block_size):
        cls = HistGradientBoostingClassifier if classes else HistGradientBoostingRegressor
        estimator = cls(max_iter=rounds, max_leaf_nodes=15, max_depth=5, max_bins=64,
                        min_samples_leaf=80, early_stopping=False, l2_regularization=4,
                        learning_rate=0.15, random_state=181).fit(x, y)
        tree = export_trees(estimator, bool(classes))
        if classes and len(estimator.classes_) != classes:
            tree = dict(kind="projected", data=dict(labels=estimator.classes_.tolist(), predictor=tree))
        check = load_predictor(tree, d, classes).predict(x[:500])
        if classes:
            expected = np.zeros_like(check)
            probabilities = estimator.predict_proba(x[:500])
            if len(estimator.classes_) == 1:
                expected[:, estimator.classes_[0]] = 1.0
            else:
                expected[:, estimator.classes_] = probabilities
        else:
            expected = estimator.predict(x[:500])
        if not np.allclose(check, expected, atol=1e-5):
            raise RuntimeError(f"{name} 提升树导出不一致")
        trees.append(tree)
        counts.append(len(y))
        print(name, "hist", sum(counts), int(n), flush=True)
    return {linear["kind"]: linear, "hist": dict(kind="ensemble", data=dict(counts=counts, models=trees))}


def measure(paths, name, model, classes):
    truth, outputs = [], []
    for path in paths:
        x, y = read(path, name)
        truth.append(y)
        outputs.append(model.predict(x))
    y, p = np.concatenate(truth), np.concatenate(outputs)
    if classes is None:
        return errors(y, p)
    return {**scores(y, p), "calibration": [calibration(y == i, p[:, i]) for i in range(classes)]}
