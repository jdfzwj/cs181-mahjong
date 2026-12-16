"""立直后：大模型、小模型和先验在同一批留出手上的覆盖。"""

from __future__ import annotations

import torch

from pathlib import Path

from .riichi_slice import OUT, SLICE_CACHE, WIDTH, SliceRanker, _keep
from .top3_data import FEAT, GENBUTSU, SHANTEN, TSUMO, UKEIRE
from .top3_train import CACHE, Ranker

BIG = Path(__file__).with_name("top3.pt")


def _hits(model, samples, device, width: int) -> list[tuple[int, int, int]]:
    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(samples), 256):
            chunk = samples[start:start + 256]
            wide = max(len(feats) for feats, _ in chunk)
            data = torch.zeros(len(chunk), wide, width, device=device)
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


def _rate(rows: list[tuple[int, int, int]]) -> tuple[float, float, float]:
    n = len(rows)
    return (
        sum(row[0] for row in rows) / n,
        sum(row[1] for row in rows) / n,
        sum(row[2] for row in rows) / n,
    )


def _prior_hits(samples) -> list[tuple[int, int, int]]:
    rows = []
    for feats, label in samples:
        score = (
            -9.0 * feats[:, SHANTEN]
            + 0.15 * feats[:, UKEIRE]
            + 4.0 * feats[:, GENBUTSU]
            + 2.0 * feats[:, TSUMO]
        )
        order = score.topk(min(3, len(feats))).indices.tolist()
        rows.append(
            (
                int(order[0] == label),
                int(label in order[:2]),
                int(label in order[: min(3, len(feats))]),
            )
        )
    return rows


def _print(name: str, rows: list[tuple[int, int, int]]) -> None:
    top1, top2, top3 = _rate(rows)
    print(f"{name} {len(rows)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)


def main() -> None:
    if SLICE_CACHE.exists():
        saved = torch.load(SLICE_CACHE, map_location="cpu", weights_only=False)
        if saved.get("width") != WIDTH:
            raise RuntimeError("立直后缓存的宽度对不上")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    big = Ranker().to(device)
    big.load_state_dict(torch.load(BIG, map_location=device, weights_only=True))
    small = SliceRanker().to(device)
    small.load_state_dict(torch.load(OUT, map_location=device, weights_only=True))
    base = torch.load(CACHE, map_location="cpu", weights_only=False)
    for name, key in (("验证", "val"), ("测试", "test")):
        full, tiny = _keep(base[key], True)
        print(f"==== {name} {len(full)} ====", flush=True)
        prior = _prior_hits(full)
        big_hits = _hits(big, full, device, FEAT)
        small_hits = _hits(small, tiny, device, WIDTH)
        _print("先验", prior)
        _print("大模型", big_hits)
        _print("小模型", small_hits)
        both3 = sum(a[2] and b[2] for a, b in zip(big_hits, small_hits))
        only_big = sum(a[2] and not b[2] for a, b in zip(big_hits, small_hits))
        only_small = sum(b[2] and not a[2] for a, b in zip(big_hits, small_hits))
        neither = sum(not a[2] and not b[2] for a, b in zip(big_hits, small_hits))
        print(f"前三 双对 {both3} 只大 {only_big} 只小 {only_small} 双错 {neither}", flush=True)
        both1 = sum(a[0] and b[0] for a, b in zip(big_hits, small_hits))
        only_big1 = sum(a[0] and not b[0] for a, b in zip(big_hits, small_hits))
        only_small1 = sum(b[0] and not a[0] for a, b in zip(big_hits, small_hits))
        print(f"前一 双对 {both1} 只大 {only_big1} 只小 {only_small1}", flush=True)


if __name__ == "__main__":
    main()
