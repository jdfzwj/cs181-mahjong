"""用天凤牌谱更新 student_init.pt 里的权重。

训练和测试按整副牌谱分开。测试始终是同一批留出的牌，训练依次用训练牌的四分之一、一半、四分之三和全部。
向听、听牌形、点棒和弃牌间隔同一次更新。点棒的算法不动，只把这项损失缩到和间隔同一量级。
不改 linear_weights.json，也不改初始权重文件。
"""

from __future__ import annotations

import time

import torch

from decision.models.student import JudgmentNet
from replay.houou import EVAL_MATCHES, TRAIN_MATCHES, select_games
from replay.tenhou import read_mjai
from simulator.tiles import RED

from .paths import BASELINES_DIR, CHECKPOINTS_DIR

INIT = CHECKPOINTS_DIR / "student_init.pt"
BASELINE = BASELINES_DIR / "student_init.pt"
CURVE = CHECKPOINTS_DIR / "student_curve.pt"
PORTIONS = (0.25, 0.5, 0.75, 1.0)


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
    fit, _, test = select_games(TRAIN_MATCHES, val=0, test=EVAL_MATCHES)
    matches = []
    bad = 0
    for record in fit + test:
        decisions, errors = read_mjai(record.events)
        if not decisions:
            raise ValueError(f"牌谱 {record.game_id} 没有可用决策")
        bad += errors
        matches.append(decisions)
        print(f"{record.split} {record.game_id} 弃牌 {len(decisions)} 失败局 {errors}", flush=True)
    held = [item for match in matches[len(fit):] for item in match]
    train = matches[:len(fit)]
    net = JudgmentNet(learning=True, seed=0)
    net.load(INIT if INIT.is_file() else BASELINE)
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
                CURVE.parent.mkdir(parents=True, exist_ok=True)
                net.save(CURVE)
    elapsed = time.perf_counter() - started
    print(f"读失败的局 {bad} 用时 {elapsed:.0f} 秒", flush=True)
    print(f"权重 {CURVE}", flush=True)


if __name__ == "__main__":
    main()
