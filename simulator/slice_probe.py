"""按多种可见条件切开，量全体模型在每一段上的覆盖。

不训练、不改权重。验证和留出仍是原来那一批。
"""

from __future__ import annotations

from collections import defaultdict

import torch

from pathlib import Path

from .top3_data import FEAT, SHANTEN
from .top3_train import CACHE, Ranker

BIG = Path(__file__).with_name("top3.pt")
SCORES = 281
KYOKU = 285
LIVE = 288
RIVER = 298
RIICHI = FEAT - 1


def _tags(feats: torch.Tensor) -> dict[str, str]:
    scores = feats[0, SCORES:SCORES + 4]
    self_score = float(scores[0])
    others = [float(scores[i]) for i in range(1, 4)]
    place = 1 + sum(other > self_score for other in others)
    gap = self_score - max(others)
    kyoku = int(round(float(feats[0, KYOKU])))
    live = float(feats[0, LIVE])
    turn = float(feats[0, RIVER:RIVER + 34].sum())
    facing = float(feats[0, RIICHI]) > 0.0
    best = float(feats[:, SHANTEN].min())
    label_dist = None
    return {
        "顺位": f"第{place}",
        "分差": "领先" if gap >= 0.2 else ("落后" if gap <= -0.2 else "胶着"),
        "场次": "南场" if kyoku >= 4 else "东场",
        "局数": "南三四" if kyoku >= 6 else ("南场前半" if kyoku >= 4 else ("东三四" if kyoku >= 2 else "东一二")),
        "牌山": "后半" if live <= 35 else "前半",
        "巡目": "18巡后" if turn >= 12 else "18巡前",
        "外面立直": "有立直" if facing else "无立直",
        "向听": "听牌" if best < 0.5 else ("一向听" if best < 1.5 else "两向听以上"),
        "南场分差": (
            ("南场-" + ("领先" if gap >= 0.2 else ("落后" if gap <= -0.2 else "胶着")))
            if kyoku >= 4
            else "非南场"
        ),
        "听牌且有立直": (
            "听牌有立直" if best < 0.5 and facing else ("听牌无立直" if best < 0.5 else "未听")
        ),
        "南三四落后": "是" if kyoku >= 6 and gap <= -0.2 else "否",
        "南三四领先": "是" if kyoku >= 6 and gap >= 0.2 else "否",
    }


def _hits(model, samples, device) -> list[tuple[int, int, int]]:
    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(samples), 256):
            chunk = samples[start:start + 256]
            wide = max(len(feats) for feats, _ in chunk)
            data = torch.zeros(len(chunk), wide, FEAT, device=device)
            mask = torch.zeros(len(chunk), wide, dtype=torch.bool, device=device)
            labels = []
            for index, (feats, label) in enumerate(chunk):
                data[index, :len(feats)] = feats
                mask[index, :len(feats)] = True
                labels.append(label)
            scores = model(data).masked_fill(~mask, -1e9)
            chosen = scores.topk(min(3, wide), dim=1).indices
            for index, label in enumerate(labels):
                order = chosen[index].tolist()
                rows.append(
                    (
                        int(order[0] == label),
                        int(label in order[:2]),
                        int(label in order[: min(3, wide)]),
                    )
                )
    return rows


def _bucket(samples, hits):
    tables = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    for (feats, _), hit in zip(samples, hits):
        for axis, value in _tags(feats).items():
            row = tables[axis][value]
            row[0] += 1
            row[1] += hit[0]
            row[2] += hit[1]
            row[3] += hit[2]
    return tables


def _print(name: str, tables) -> None:
    print(f"==== {name} ====", flush=True)
    for axis in tables:
        print(f"-- {axis} --", flush=True)
        items = sorted(tables[axis].items(), key=lambda item: (-item[1][0], item[0]))
        for value, (n, h1, h2, h3) in items:
            if n < 1:
                continue
            print(
                f"{value}\t{n}\t前一 {h1 / n:.3f}\t前二 {h2 / n:.3f}\t前三 {h3 / n:.3f}",
                flush=True,
            )


def main() -> None:
    saved = torch.load(CACHE, map_location="cpu", weights_only=False)
    if saved.get("feat") != FEAT:
        raise RuntimeError("缓存的特征和现在的对不上")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ranker().to(device)
    model.load_state_dict(torch.load(BIG, map_location=device, weights_only=True))
    for name, key in (("验证", "val"), ("测试", "test")):
        samples = saved[key]
        hits = _hits(model, samples, device)
        total = len(samples)
        top1 = sum(h[0] for h in hits) / total
        top2 = sum(h[1] for h in hits) / total
        top3 = sum(h[2] for h in hits) / total
        print(f"{name}全体 {total} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
        _print(name, _bucket(samples, hits))


if __name__ == "__main__":
    main()
