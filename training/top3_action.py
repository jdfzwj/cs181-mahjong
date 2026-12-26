"""训练 Top3 的两层 ReLU 全动作候选排序器。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from decision.actions import TOP3_ACTION_COLUMNS
from .stream import grouped_blocks


def _ranges(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    boundaries = np.flatnonzero(np.diff(groups)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(groups)]))
    return starts, ends


def _normalization(paths, block_size):
    total = 0
    sums = squares = None
    for values, _, _ in grouped_blocks(paths, "top3_action", block_size):
        precise = values.astype(np.float64)
        sums = precise.sum(0) if sums is None else sums + precise.sum(0)
        squares = np.square(precise).sum(0) if squares is None else squares + np.square(precise).sum(0)
        total += len(values)
    if not total:
        raise ValueError("Top3 全动作训练集没有候选行")
    center = sums / total
    scale = np.sqrt(np.maximum(squares / total - np.square(center), 0)).clip(0.03)
    return center.astype("f4"), scale.astype("f4")


def _group_loss(logits, labels, starts, ends):
    import torch
    from torch.nn import functional as functional

    losses = []
    for start, end in zip(starts, ends, strict=True):
        target = int(torch.argmax(labels[start:end]).item())
        losses.append(functional.cross_entropy(
            logits[start:end].reshape(1, -1),
            torch.tensor([target], dtype=torch.long, device=logits.device),
        ))
    return torch.stack(losses).mean()


def _metrics(paths, model, center, scale, block_size):
    import torch

    loss = hits = correct = decisions = 0
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        for x, groups, labels in grouped_blocks(paths, "top3_action", block_size):
            values = (x - center) / scale
            logits = model(torch.from_numpy(values.astype("f4")).to(device)).cpu().numpy()[:, 0]
            starts, ends = _ranges(groups)
            for start, end in zip(starts, ends, strict=True):
                target = int(np.argmax(labels[start:end]))
                scores = logits[start:end].astype(np.float64)
                scores -= scores.max()
                probabilities = np.exp(scores)
                probabilities /= probabilities.sum()
                order = np.argsort(-probabilities)
                loss -= np.log(max(float(probabilities[target]), 1e-12))
                hits += target in order[:3]
                correct += int(order[0] == target)
                decisions += 1
    if not decisions:
        raise ValueError("Top3 全动作验证集没有决策组")
    return {
        "choice_log_loss": float(loss / decisions),
        "top3_hit_rate": float(hits / decisions),
        "choice_accuracy": float(correct / decisions),
        "decisions": decisions,
    }


def _group_batches(x, groups, labels, group_batch_size):
    starts, ends = _ranges(groups)
    for first in range(0, len(starts), group_batch_size):
        last = min(first + group_batch_size, len(starts))
        start, end = int(starts[first]), int(ends[last - 1])
        local_starts = starts[first:last] - start
        local_ends = ends[first:last] - start
        yield x[start:end], labels[start:end], local_starts, local_ends


def fit(train_paths, validation_paths, *, epochs=3, block_size=100000,
        group_batch_size=256, learning_rate=0.001, device="cpu") -> tuple[dict, dict]:
    """按每个真实决策窗口计算组内 softmax 交叉熵。"""
    import torch
    from torch import nn

    if not train_paths or not validation_paths or epochs < 1:
        raise ValueError("Top3 全动作训练和验证分片不能为空，训练轮数必须为正")
    torch.manual_seed(181)
    center, scale = _normalization(train_paths, block_size)
    target = torch.device(device)
    model = nn.Sequential(
        nn.Linear(len(TOP3_ACTION_COLUMNS), 768), nn.ReLU(),
        nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, 1),
    ).to(target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    rng = np.random.default_rng(181)
    best_validation = None
    best_state = None

    for epoch in range(epochs):
        model.train()
        for x, groups, labels in grouped_blocks(train_paths, "top3_action", block_size):
            for batch_x, batch_y, starts, ends in _group_batches(x, groups, labels, group_batch_size):
                order = rng.permutation(len(starts))
                for selection in np.array_split(order, max(1, int(np.ceil(len(order) / 64)))):
                    selected_x = np.concatenate([
                        batch_x[starts[index]:ends[index]] for index in selection
                    ])
                    selected_y = np.concatenate([
                        batch_y[starts[index]:ends[index]] for index in selection
                    ])
                    counts = np.asarray([ends[index] - starts[index] for index in selection])
                    offsets = np.concatenate(([0], np.cumsum(counts)))
                    features = torch.from_numpy(((selected_x - center) / scale).astype("f4")).to(target)
                    truth = torch.from_numpy(selected_y.astype("f4")).to(target)
                    logits = model(features)[:, 0]
                    loss = _group_loss(logits, truth, offsets[:-1], offsets[1:])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
        validation = _metrics(validation_paths, model, center, scale, block_size)
        if best_validation is None or validation["choice_log_loss"] < best_validation["choice_log_loss"]:
            best_validation = validation
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        print("top3_action relu", epoch + 1, validation["choice_log_loss"], flush=True)

    model.load_state_dict(best_state)
    model.cpu()
    validation = best_validation
    layers = []
    linear = [module for module in model if isinstance(module, nn.Linear)]
    for module in linear:
        layers.append({"weight": module.weight.detach().numpy().tolist(),
                       "bias": module.bias.detach().numpy().tolist()})
    record = {
        "version": 2,
        "kind": "relu",
        "objective": "grouped-choice-softmax",
        "features": list(TOP3_ACTION_COLUMNS),
        "width": 768,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "layers": layers,
        "validation": validation,
    }
    return record, validation
