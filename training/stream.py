"""按整场切分的磁盘批次训练。提升树分批拟合，按训练行数加权集成。"""

import numpy as np

from decision.predictors import load_predictor
from decision.events import ROLES
from decision.leaf import EVENTS, RankResidual
from decision.payment import BASE_PAYMENT_COLUMNS, BASE_POINTS, PAYMENT_CONTEXTS
from decision.value import RANK_UTILITY

from .metrics import calibration, errors, scores


def read(path, name):
    with np.load(path) as data:
        if name in ("tenpai", "rank", "response"):
            m = data[name]
            return m[:, :-1], m[:, -1].astype(int)
        if name == "response_value":
            m = data[name]
            return m[:, :-1], m[:, -1]
        if name == "ron":
            m = data["danger"]
            if not path.name.startswith("train"):
                m = m[m[:, -2] == 1]
            return m[:, :-2], m[:, -1].astype(int)
        if name == "pay":
            m = data["pay"]
            values = {value: index for index, value in enumerate(BASE_POINTS)}
            labels = np.asarray([values[int(amount)] for amount in m[:, -1]], dtype=int)
            return m[:, :len(BASE_PAYMENT_COLUMNS)], labels
    with np.load(path.parent / "targets" / path.name) as data:
        if name == "roles":
            return data["roles_x"], data["roles"]
        if name == "reach":
            return data["reach_x"], data["reach"]
        x, y = data["x"], data[name]
        if name in ("points", "value", "residual"):
            continues = data["event"] == 0
            return x[continues], y[continues]
        return x, y


def grouped_read(path, name):
    with np.load(path) as data:
        rows = data[name]
        return rows[:, :-2], rows[:, -2].astype(np.int64), rows[:, -1].astype(np.int8)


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
        residual = label - RankResidual.baseline(rank, x)
        dest = path.parent / "targets" / path.name
        dest.parent.mkdir(exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        event, mask, payer, reaches = data["events"].T
        eligible = (event > 0) & (event != EVENTS.index("abort"))
        roles = {role: i for i, role in enumerate(ROLES)}
        indices = np.flatnonzero(eligible)
        indices = np.asarray([i for i in indices if (mask[i], payer[i]) in roles], dtype=int)
        roles_x = np.column_stack((x[indices], event[indices, None] == np.arange(1, len(EVENTS))))
        role_y = np.asarray([roles[mask[i], payer[i]] for i in indices], dtype=int)
        with tmp.open("wb") as f:
            np.savez_compressed(f, x=x, points=rows[:, -3], value=label, residual=residual, event=event,
                                roles_x=roles_x, roles=role_y,
                                reach_x=x[event > 0], reach=reaches[event > 0])
        tmp.replace(dest)


def blocks(paths, name, size):
    return batch_rows((read(path, name) for path in paths), size)


def batch_rows(shards, size):
    rows, labels, n = [], [], 0
    for x, y in shards:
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


def train_trees(batches, name, classes, *, rounds, max_leaf_nodes=15, max_depth=5):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    trees, counts = [], []
    estimator_cls = HistGradientBoostingClassifier if classes else HistGradientBoostingRegressor
    for x, y in batches:
        estimator = estimator_cls(max_iter=rounds, max_leaf_nodes=max_leaf_nodes, max_depth=max_depth, max_bins=64,
                                  min_samples_leaf=80, early_stopping=False, l2_regularization=4,
                                  learning_rate=0.15, random_state=181).fit(x, y)
        tree = export_trees(estimator, bool(classes))
        if classes and len(estimator.classes_) != classes:
            tree = dict(kind="projected", data=dict(labels=estimator.classes_.tolist(), predictor=tree))
        check = load_predictor(tree, x.shape[1], classes).predict(x[:500])
        if classes:
            expected = np.zeros_like(check)
            probabilities = estimator.predict_proba(x[:500])
            if len(estimator.classes_) == 1:
                expected[:, estimator.classes_[0]] = 1.0
            else:
                expected[:, estimator.classes_] = probabilities
        else:
            expected = estimator.predict(x[:500])
        if not np.allclose(check, expected, atol=5e-5):
            difference = np.abs(check - expected)
            row, column = np.unravel_index(np.argmax(difference), difference.shape)
            raise RuntimeError(
                f"{name} 提升树导出不一致 "
                f"max_diff={difference[row, column]:.8g} row={row} class={column} "
                f"actual={check[row].tolist()} expected={expected[row].tolist()}"
            )
        trees.append(tree)
        counts.append(len(y))
        print(name, "hist", sum(counts), flush=True)
    return dict(kind="ensemble", data=dict(counts=counts, models=trees))


def train(paths, name, classes, *, rounds, block_size):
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
    hist = train_trees(blocks(paths, name, block_size), name, classes, rounds=rounds)
    return {linear["kind"]: linear, "hist": hist}


def payment_support(paths):
    counts = np.zeros((len(PAYMENT_CONTEXTS), len(BASE_POINTS)), dtype=np.int64)
    for path in paths:
        x, y = read(path, "pay")
        context = x[:, 1].astype(int) * 2 + x[:, 2].astype(int)
        np.add.at(counts, (context, y), 1)
    if np.any(counts.sum(axis=1) == 0):
        raise ValueError("训练集没有覆盖全部庄闲、自摸及荣和场景")
    return counts > 0


def measure(paths, name, model, classes, *, support=None):
    truth, outputs = [], []
    for path in paths:
        x, y = read(path, name)
        truth.append(y)
        predicted = model.predict(x)
        if support is not None:
            context = x[:, 1].astype(int) * 2 + x[:, 2].astype(int)
            valid = support[context]
            predicted *= valid
            total = predicted.sum(axis=1, keepdims=True)
            predicted = np.divide(predicted, total, out=valid / valid.sum(axis=1, keepdims=True),
                                  where=total > 0)
        outputs.append(predicted)
    y, p = np.concatenate(truth), np.concatenate(outputs)
    if classes is None:
        return errors(y, p)
    return {**scores(y, p), "calibration": [calibration(y == i, p[:, i]) for i in range(classes)]}
