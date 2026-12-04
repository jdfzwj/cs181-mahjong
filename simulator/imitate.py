"""用牌谱直接学弃牌。

测试的 4 副和之前那次留出的是同一批，不参与训练。
网络直接看牌桌和打出之后的手，不再经过 8 个数的瓶颈。
"""

from __future__ import annotations

import gzip
import random
import re
import time
import urllib.request
from pathlib import Path

import torch
from torch import nn

from .shanten import shanten
from .tenhou import read_match
from .train_logs import EVAL_MATCHES, _ids, _log

FEAT = 3 * 71 + 154 + 34 + 34 + 3
OUT = Path(__file__).with_name("imitate.pt")
EXTRA = 160
HOURS = (
    "2026120108",
    "2026120112",
    "2026120118",
    "2026120121",
    "2026120308",
    "2026120312",
    "2026120318",
    "2026120321",
    "2026113012",
    "2026113018",
    "2026113021",
    "2026112818",
    "2026112821",
)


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


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "cs181-mahjong"})
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read()


def _extra(exclude: set[str]) -> list[str]:
    found = []
    seen = set(exclude)
    for hour in HOURS:
        url = f"https://tenhou.net/sc/raw/dat/scc{hour}.html.gz"
        try:
            text = gzip.decompress(_fetch(url)).decode("utf-8", "replace")
        except Exception as exc:
            print(f"索引失败 {hour} {exc}", flush=True)
            continue
        for line in text.split("<br>"):
            if "四鳳南喰赤" not in line:
                continue
            match = re.search(r"log=([0-9a-z-]+)", line)
            if match is None or match.group(1) in seen:
                continue
            seen.add(match.group(1))
            found.append(match.group(1))
            if len(found) >= EXTRA:
                return found
    return found


def _rows(decision) -> tuple[torch.Tensor, int] | None:
    actions = decision.view.actions
    if decision.shown not in actions or len(actions) < 2:
        return None
    context = decision.table.context
    opened = int(round(sum(context[119:153]) / 3.0))
    left = max(1, 4 - min(4, opened))
    seats = [value for seat in decision.table.seats for value in seat]
    rows = []
    label = 0
    for index, action in enumerate(actions):
        cand = decision.view.candidate(action)
        kind = [0.0] * 34
        kind[cand.kind] = 1.0
        counts = [int(value) for value in cand.hand]
        distance = float(shanten(counts, left))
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
    base = _ids()
    test_ids = base[-EVAL_MATCHES:]
    train_ids = base[:-EVAL_MATCHES]
    more = _extra(set(base))
    print(f"原训练 {len(train_ids)} 新牌谱 {len(more)} 测试 {len(test_ids)}", flush=True)
    train_ids = train_ids + more
    val_ids = train_ids[-8:]
    fit_ids = train_ids[:-8]

    def load(ids, title):
        groups = []
        for index, log_id in enumerate(ids, start=1):
            decisions, errors = read_match(_log(log_id), labels=False)
            groups.append(_pack(decisions))
            if index % 10 == 0 or index == len(ids):
                print(f"{title} {index}/{len(ids)} 失败局 {errors}", flush=True)
        return [sample for group in groups for sample in group]

    fit = load(fit_ids, "训练")
    val = load(val_ids, "验证")
    test = load(test_ids, "测试")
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
