"""离线在同一隐藏牌局内依次尝试所有合法弃牌，得到四家结算监督标签。

引擎副本保留同一牌山以降低比较噪声。所有特征都先从本家可见观测提取，
任何暗手或牌山都不会写入特征。同一场半庄只出现在一个数据分区。
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from decision import Greedy, PostRiichi, TurnView
from decision.guarded import GuardedDiscard
from decision.hanchan import RANK_UTILITY, Table
from decision.hand_features import FEATURES, MoveFeatures
from decision.model import PlanningModel
from simulator import Discard, Match

CLASSES = ("hero_tsumo", "hero_ron", "hero_deal", "other_tsumo", "sideways", "draw", "abort")
CONTINUE = len(CLASSES)
METADATA = ("seed", "group", "seat", "behavior", "immediate", "short", "outcome", "net", "value")
_MODEL = None
_PROB = None


def _initialize(checkpoint: Path, probability: float):
    global _MODEL, _PROB
    _MODEL = PlanningModel.load(checkpoint)
    _PROB = probability


def classify(hand, player, live: int) -> str:
    wins = [event for event in hand.events if event["type"] == "hora"]
    ours = next((ev for ev in wins if ev["actor"] == player), None)
    if ours:
        return "hero_tsumo" if ours["target"] == player else "hero_ron"
    if any(won["target"] == player for won in wins):
        return "hero_deal"
    if any(won["actor"] == won["target"] for won in wins):
        return "other_tsumo"
    if wins:
        return "sideways"
    return "draw" if live <= 0 else "abort"


def choose_policies(mode: int) -> list:
    # 两种不同的攻防强度，避免候选标签只拟合完全进攻的对手。
    return [Greedy() if mode == 0 or seat % 2 else PostRiichi(GuardedDiscard()) for seat in range(4)]


def settle(branch: Match, player: int) -> float:
    if branch.finished:
        return 2.5 - branch.env.ranks()[player]
    following = Table.from_position(next(iter(branch.positions.values())))
    return float(_MODEL.rank.predict(following.rank_features(player)) @ RANK_UTILITY)


def _play_from(match: Match, agents: list, player: int, action, table: Table):
    branch = match.fork_for_training()
    before = branch.live_count
    result = branch.step({player: action})
    immediate = False
    short = True
    on_discard = True
    while result is None:
        choices = {seat: agents[seat].react(pos) for seat, pos in branch.positions.items()}
        if isinstance(choices.get(player), Discard):
            short = False
        before = branch.live_count
        result = branch.step(choices)
        if on_discard and result is not None:
            immediate = any(ev["type"] == "hora" and ev["target"] == player and ev["actor"] != player
                            for ev in result.events)
        on_discard = False
    outcome = classify(result, player, before)
    label = CLASSES.index(outcome)
    return (int(immediate), label if short else CONTINUE, label, result.scores[player] - table.scores[player],
            settle(branch, player))


def _one(seed: int) -> np.ndarray:
    rng = random.Random(seed)
    match = Match(seed=seed)
    mode = seed % 2
    agents = choose_policies(mode)
    rows = []
    group = 0
    while not match.finished:
        first = next(iter(match.positions.values()))
        if len(match.positions) == 1 and first.discards and rng.random() < _PROB:
            view = TurnView.from_position(first)
            if view.post_riichi_choice:
                features = MoveFeatures(view, _MODEL.threat)
                table = Table.from_position(first)
                for action in view.actions:
                    row = features.row(action)
                    end = _play_from(match, agents, view.player, action, table)
                    rows.append((seed, group, view.player, mode, *end, *row))
                group += 1
        match.step({seat: agents[seat].react(pos) for seat, pos in match.positions.items()})
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(METADATA) + len(FEATURES))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=81000)
    parser.add_argument("--games", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sample", type=float, default=0.14)
    args = parser.parse_args()
    if min(args.games, args.workers) <= 0 or not 0 < args.sample <= 1 or args.output.exists():
        parser.error("参数无效或输出已存在")
    seeds = range(args.start, args.start + args.games)
    batches = []
    totals = Counter()

    def consume(stream):
        for i, rows in enumerate(stream, 1):
            if len(rows):
                totals.update(rows=len(rows), scenarios=len(np.unique(rows[:, 1])), matches=1)
                batches.append(rows)
            if i % 100 == 0 or i == args.games:
                print(f"{i}/{args.games} 场 · {totals['scenarios']} 个局面 · {totals['rows']} 次分叉", flush=True)

    if args.workers == 1:
        _initialize(args.model, args.sample)
        consume(map(_one, seeds))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_initialize,
                                 initargs=(args.model, args.sample)) as pool:
            consume(pool.map(_one, seeds, chunksize=4))
    if not batches:
        raise RuntimeError("没有采集到立直后局面")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, rows=np.concatenate(batches),
                            metadata=np.array(METADATA), features=np.array(FEATURES),
                            config=json.dumps({"start": args.start, "games": args.games,
                                               "sample": args.sample, **totals}))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
