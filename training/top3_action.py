"""在每个合法动作组内训练 Top3 的两层 ReLU 候选评分器。"""

from __future__ import annotations

import numpy as np

from decision.actions import TOP3_ACTION_COLUMNS
from opponents.top3 import FEATURE_COUNT, PRIOR_COLUMNS, Top3

from .stream import grouped_blocks

PRIOR_WEIGHT = 0.05
DISCARD_COLUMNS = [TOP3_ACTION_COLUMNS.index(f"action_type_{name}")
                   for name in ("discard", "riichi")]


def _normalization(paths, block_size):
    total = 0
    sums = np.zeros(len(TOP3_ACTION_COLUMNS))
    squares = sums.copy()
    for values, _, _ in grouped_blocks(paths, "top3_action", block_size):
        sums += values.sum(0, dtype=np.float64)
        squares += np.einsum("ij,ij->j", values, values, dtype=np.float64)
        total += len(values)
    if not total:
        raise ValueError("Top3 全动作训练集没有候选行")
    center = sums / total
    scale = np.sqrt(np.maximum(squares / total - np.square(center), 0)).clip(0.03)
    return center.astype("f4"), scale.astype("f4")


def _batches(paths, block_size, batch_size, rng=None):
    for x, groups, labels in grouped_blocks(paths, "top3_action", block_size):
        starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
        lengths = np.diff(np.r_[starts, len(groups)])
        order = np.arange(len(starts)) if rng is None else rng.permutation(len(starts))
        for first in range(0, len(order), batch_size):
            ids = order[first:first + batch_size]
            offsets = np.arange(lengths[ids].max())
            mask = offsets < lengths[ids, None]
            rows = starts[ids, None] + offsets
            values = x[rows[mask]]
            chosen = np.zeros_like(mask, dtype=np.int8)
            chosen[mask] = labels[rows[mask]]
            if np.any(chosen.sum(axis=1) != 1):
                raise ValueError("每组合法候选应恰有一个真人选择")
            yield values, mask, chosen.argmax(axis=1)


def fit(train_paths, validation_paths, holdout_paths, *, checkpoint, epochs=3,
        block_size=100000, batch_size=1024, device="cpu") -> tuple[dict, dict]:
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(181)
    rng = np.random.default_rng(181)
    device = torch.device(device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    center, scale = _normalization(train_paths, block_size)
    center_tensor = torch.from_numpy(center).to(device)
    scale_tensor = torch.from_numpy(scale).to(device)
    frozen = Top3.load(checkpoint)
    layers = tuple((torch.from_numpy(w).to(device), torch.from_numpy(b).to(device))
                   for w, b in frozen.layers)
    prior = torch.from_numpy(frozen.prior).to(device)
    width = 256
    model = nn.Sequential(
        nn.Linear(len(TOP3_ACTION_COLUMNS), width), nn.ReLU(),
        nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

    def scores(x, mask):
        x = torch.from_numpy(x).to(device)
        mask = torch.from_numpy(mask).to(device)
        with torch.no_grad():
            old = x[:, :FEATURE_COUNT]
            hidden = old
            for w, b in layers[:-1]:
                hidden = torch.relu(hidden @ w + b)
            w, b = layers[-1]
            old_score = 6 * torch.tanh((hidden @ w + b)[:, 0]) + old[:, PRIOR_COLUMNS] @ prior
            old_score *= x[:, DISCARD_COLUMNS].sum(1)
        logits = model((x - center_tensor) / scale_tensor)[:, 0] + PRIOR_WEIGHT * old_score
        return torch.full(mask.shape, -torch.inf, device=device).masked_scatter(mask, logits)

    def measure(paths):
        totals = torch.zeros(3, device=device, dtype=torch.float64)
        decisions = 0
        model.eval()
        with torch.inference_mode():
            for x, mask, labels in _batches(paths, block_size, batch_size):
                labels = torch.from_numpy(labels).to(device)
                logits = scores(x, mask)
                picks = logits.topk(min(3, logits.shape[1]), dim=1).indices
                totals += torch.stack((
                    F.cross_entropy(logits, labels, reduction="sum"),
                    (picks == labels[:, None]).any(1).sum(),
                    (picks[:, 0] == labels).sum(),
                ))
                decisions += len(labels)
        if not decisions:
            raise ValueError("Top3 全动作评估集没有决策组")
        loss, hit, correct = (totals / decisions).tolist()
        return dict(choice_log_loss=loss, top3_hit_rate=hit, choice_accuracy=correct,
                    decisions=decisions)

    validation = []
    best = None
    for epoch in range(epochs):
        model.train()
        for x, mask, labels in _batches(train_paths, block_size, batch_size, rng):
            logits = scores(x, mask)
            loss = F.cross_entropy(logits, torch.from_numpy(labels).to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        result = measure(validation_paths)
        validation.append(result)
        if best is None or result["choice_log_loss"] < validation[best]["choice_log_loss"]:
            best = epoch
            weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print("top3_action relu", epoch + 1, result, flush=True)

    model.load_state_dict(weights)
    holdout = measure(holdout_paths)
    model.cpu()
    layers = [dict(weight=layer.weight.detach().tolist(), bias=layer.bias.detach().tolist())
              for layer in model if isinstance(layer, nn.Linear)]
    record = dict(version=3, kind="relu", objective="grouped-choice-softmax",
                  features=list(TOP3_ACTION_COLUMNS), width=width, center=center.tolist(),
                  scale=scale.tolist(), layers=layers, prior_weight=PRIOR_WEIGHT)
    return record, dict(selected_epoch=best + 1, validation=validation, holdout=holdout)
