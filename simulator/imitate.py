"""用牌谱直接学弃牌。

测试集按完整半庄划分，与两层网络和 Top3 共用。
网络直接看牌桌和打出之后的手，不再经过 8 个数的瓶颈。
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import torch
from torch import nn

from .shanten import shanten
from .tenhou import read_mjai
from .houou import TRAIN_MATCHES, VAL_MATCHES, select_games

FEAT = 3 * 71 + 154 + 34 + 34 + 3
OUT = Path(__file__).with_name("imitate.pt")
EXTRA = 160


class Imitate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEAT, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats).squeeze(-1)


def _rows(decision) -> tuple[torch.Tensor, int] | None:
    actions = decision.view.actions
    if decision.shown not in actions or len(actions) < 2:
        return None
    context = decision.table.context
    seats = [value for seat in decision.table.seats for value in seat]
    rows = []
    label = 0
    for index, action in enumerate(actions):
        cand = decision.view.candidate(action)
        kind = [0.0] * 34
        kind[cand.kind] = 1.0
        counts = [int(value) for value in cand.hand]
        distance = float(shanten(counts))
        rows.append(seats + list(context) + list(cand.hand) + kind + [cand.aka, cand.declare, distance])
        if action == decision.shown:
            label = index
    return torch.tensor(rows, dtype=torch.float32), label


def _pack(decisions) -> list[tuple[torch.Tensor, int]]:
    packed = []
    for decision in decisions:
        row = _rows(decision)
        if row is not None:
            packed.append(row)
    return packed


def _rates(model: Imitate, samples, device: torch.device) -> tuple[float, float, float]:
    hit = 0
    greedy = 0
    chance = 0.0
    model.eval()
    with torch.no_grad():
        for feats, label in samples:
            scores = model(feats.to(device))
            hit += int(scores.argmax().item()) == label
            greedy += int(feats[:, -1].argmin().item()) == label
            chance += 1.0 / len(feats)
    total = len(samples)
    return hit / total, greedy / total, chance / total


def _epoch(model, opt, samples, device) -> float:
    random.shuffle(samples)
    model.train()
    total = 0.0
    batch = 64
    for start in range(0, len(samples), batch):
        chunk = samples[start:start + batch]
        width = max(len(feats) for feats, _ in chunk)
        data = torch.zeros(len(chunk), width, FEAT, device=device)
        mask = torch.zeros(len(chunk), width, dtype=torch.bool, device=device)
        labels = torch.empty(len(chunk), dtype=torch.long, device=device)
        for index, (feats, label) in enumerate(chunk):
            data[index, :len(feats)] = feats.to(device)
            mask[index, :len(feats)] = True
            labels[index] = label
        opt.zero_grad()
        scores = model(data).masked_fill(~mask, -1e9)
        loss = torch.nn.functional.cross_entropy(scores, labels)
        loss.backward()
        opt.step()
        total += float(loss) * len(chunk)
    return total / len(samples)


def main() -> None:
    started = time.perf_counter()
    fit_games, val_games, test_games = select_games(TRAIN_MATCHES + EXTRA - VAL_MATCHES)

    def load(games, title):
        samples = []
        for index, game in enumerate(games, start=1):
            decisions, errors = read_mjai(game.events, labels=False)
            samples.extend(_pack(decisions))
            if errors or index % 10 == 0 or index == len(games):
                print(f"{title} {index}/{len(games)} 失败局 {errors}", flush=True)
        if not samples:
            raise ValueError(f"{title}没有可用样本")
        return samples

    fit = load(fit_games, "训练")
    val = load(val_games, "验证")
    test = load(test_games, "测试")
    print(f"样本 训练 {len(fit)} 验证 {len(val)} 测试 {len(test)}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Imitate().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_rate = -1.0
    best = None
    idle = 0
    for epoch in range(12):
        loss = _epoch(model, opt, fit, device)
        rate, greedy, chance = _rates(model, val, device)
        print(
            f"第 {epoch + 1} 轮 损失 {loss:.3f} 验证 {rate:.3f} 向听优先 {greedy:.3f} 乱选 {chance:.3f}",
            flush=True,
        )
        if rate > best_rate:
            best_rate = rate
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            idle = 0
        else:
            idle += 1
            if idle >= 2:
                break
    model.load_state_dict(best)
    torch.save(best, OUT)
    rate, greedy, chance = _rates(model, test, device)
    fit_rate, _, _ = _rates(model, fit, device)
    elapsed = time.perf_counter() - started
    print(f"用时 {elapsed:.0f} 秒", flush=True)
    print(f"测试有比较 {len(test)} 模型 {rate:.3f} 向听优先 {greedy:.3f} 乱选 {chance:.3f}", flush=True)
    print(f"训练有比较 {len(fit)} 模型 {fit_rate:.3f}", flush=True)
    print(f"权重 {OUT}", flush=True)


if __name__ == "__main__":
    main()
