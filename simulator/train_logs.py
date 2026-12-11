"""用天凤牌谱更新 student_init.pt 里的权重。

训练和测试按整副牌谱分开。测试始终是同一批留出的牌，训练依次用训练牌的四分之一、一半、四分之三和全部。
向听、听牌形、点棒和弃牌间隔同一次更新。点棒的算法不动，只把这项损失缩到和间隔同一量级。
不改 linear_weights.json，也不改初始权重文件。
"""

from __future__ import annotations

import gzip
import re
import time
import urllib.request
from pathlib import Path

import torch

from .net import JudgmentNet
from .tenhou import RED, read_match

TRAIN_MATCHES = 24
EVAL_MATCHES = 4
INDEXES = (
    "https://tenhou.net/sc/raw/dat/scc2026120200.html.gz",
    "https://tenhou.net/sc/raw/dat/scc2026120212.html.gz",
    "https://tenhou.net/sc/raw/dat/scc2026120220.html.gz",
)
INIT = Path(__file__).with_name("student_init.pt")
CURVE = Path(__file__).with_name("student_curve.pt")
CACHE = Path(__file__).with_name("_logs")
PORTIONS = (0.25, 0.5, 0.75, 1.0)


def _fetch(url: str) -> bytes:
    last = None
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "cs181-mahjong"})
            with urllib.request.urlopen(request, timeout=40) as response:
                return response.read()
        except (TimeoutError, OSError) as exc:
            last = exc
            time.sleep(3 + attempt * 4)
    raise last


def _ids() -> list[str]:
    found = []
    for url in INDEXES:
        text = gzip.decompress(_fetch(url)).decode("utf-8", "replace")
        for line in text.split("<br>"):
            if "四鳳南喰赤" not in line:
                continue
            match = re.search(r"log=([0-9a-z-]+)", line)
            if match:
                found.append(match.group(1))
        if len(found) >= TRAIN_MATCHES + EVAL_MATCHES:
            break
    return found[: TRAIN_MATCHES + EVAL_MATCHES]


def _log(log_id: str) -> str:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{log_id}.xml"
    if not path.exists() or path.stat().st_size == 0:
        path.write_bytes(_fetch(f"https://tenhou.net/0/log/?{log_id}"))
    return path.read_text(encoding="utf-8")


def _same(view, picked, shown) -> bool:
    return (
        picked.riichi == shown.riichi
        and view.kind(picked) == view.kind(shown)
        and (picked.uid in RED) == (shown.uid in RED)
    )


def _score(net: JudgmentNet, decisions) -> tuple[int, int, int, int]:
    exact = ranked = multi = multi_exact = 0
    for item in decisions:
        if item.shown is None or not item.view.actions:
            continue
        picked = net.choose(item.view)
        hit = _same(item.view, picked, item.shown)
        exact += hit
        ranked += 1
        if len(item.view.actions) >= 2:
            multi += 1
            multi_exact += hit
    return exact, ranked, multi_exact, multi


def _target(item) -> torch.Tensor:
    return torch.tensor(item.target, dtype=torch.float32)


def _scale(net: JudgmentNet, decisions) -> float:
    margin_total = 0.0
    threat_total = 0.0
    count = 0
    for item in decisions:
        margin, threat = net.pair_values(item.view, item.shown, item.table, _target(item))
        if margin is None:
            continue
        margin_total += margin
        threat_total += threat
        count += 1
    if count == 0 or threat_total == 0:
        return 1.0
    return (margin_total / count) / (threat_total / count)


def _fit(net: JudgmentNet, decisions, threat_scale: float) -> None:
    for item in decisions:
        net.learn_pair(item.view, item.shown, item.table, _target(item), threat_scale)


def _line(seen: int, total: int, scored: tuple[int, int, int, int]) -> None:
    exact, ranked, multi_exact, multi = scored
    print(f"训练 {seen}/{total} 留出弃牌 {ranked} 一致 {exact} 有比较 {multi} 一致 {multi_exact}", flush=True)


def main() -> None:
    started = time.perf_counter()
    ids = _ids()
    if len(ids) <= EVAL_MATCHES:
        raise RuntimeError(f"牌谱只有 {len(ids)} 副")
    print(f"牌谱 {len(ids)} 副", flush=True)
    matches = []
    bad = 0
    for index, log_id in enumerate(ids, start=1):
        decisions, errors = read_match(_log(log_id))
        bad += errors
        matches.append(decisions)
        print(f"读入 {index}/{len(ids)} 弃牌 {len(decisions)} 读失败的局 {errors}", flush=True)
    held = [item for match in matches[-EVAL_MATCHES:] for item in match]
    train = matches[:-EVAL_MATCHES]
    net = JudgmentNet(learning=True, seed=0)
    net.load(INIT)
    threat_scale = _scale(net, train[0])
    print(f"向听点棒缩放 {threat_scale:.4f}", flush=True)
    cuts = []
    for portion in PORTIONS:
        cut = max(1, int(round(len(train) * portion)))
        if cut not in cuts:
            cuts.append(cut)
    cuts.sort()
    _line(0, len(train), _score(net, held))
    seen = 0
    for decisions in train:
        _fit(net, decisions, threat_scale)
        seen += 1
        if seen in cuts:
            _line(seen, len(train), _score(net, held))
            if seen == len(train):
                net.save(CURVE)
    elapsed = time.perf_counter() - started
    print(f"读失败的局 {bad} 用时 {elapsed:.0f} 秒", flush=True)
    print(f"权重 {CURVE}", flush=True)


if __name__ == "__main__":
    main()
