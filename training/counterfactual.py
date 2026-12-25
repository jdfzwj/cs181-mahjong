"""离线在同一隐藏牌局内依次尝试所有合法弃牌，得到四家结算监督标签。

引擎副本保留同一牌山以降低比较噪声。所有特征都先从本家可见观测提取，
任何暗手或牌山都不会写入特征。同一场半庄只出现在一个数据分区。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from decision import TurnView
from decision.guarded import GuardedDiscard
from decision.hanchan import RANK_UTILITY, Table
from decision.hand_features import FEATURES, MoveFeatures
from decision.model import PlanningModel
from replay.houou import GameLog, select_games
from replay.takeover import scenarios
from simulator import Discard, Match

CLASSES = ("hero_tsumo", "hero_ron", "hero_deal", "other_tsumo", "sideways", "draw", "abort")
CONTINUE = len(CLASSES)
METADATA = ("game", "hand", "seat", "split", "immediate", "short", "outcome", "net", "value")
_MODEL = None


def _initialize(checkpoint: Path):
    global _MODEL
    _MODEL = PlanningModel.load(checkpoint)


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


def settle(branch: Match, player: int) -> float:
    if branch.finished:
        return 2.5 - branch.env.ranks()[player]
    following = Table.from_position(next(iter(branch.positions.values())))
    return float(_MODEL.rank.predict(following.rank_features(player)) @ RANK_UTILITY)


def _play_from(match: Match, agents: list, player: int, action, table: Table):
    branch = match.fork()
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


def _one(job: tuple[int, GameLog, int]) -> tuple[np.ndarray, Counter]:
    number, game, seed = job
    split = ("train", "val", "test").index(game.split)
    stats = Counter()
    agents = [GuardedDiscard() for _ in range(4)]
    rows = []
    for case in scenarios(game, seed, stats):
        first = case.match.positions[case.seat]
        view = TurnView.from_position(first)
        features = MoveFeatures(view, _MODEL.threat)
        table = Table.from_position(first)
        for action in view.actions:
            row = features.row(action)
            end = _play_from(case.match, agents, case.seat, action, table)
            rows.append((number, case.index, case.seat, split, *end, *row))
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(METADATA) + len(FEATURES)), stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--seed", type=int, default=181)
    parser.add_argument("--train", type=int, default=12000)
    parser.add_argument("--val", type=int, default=1200)
    parser.add_argument("--test", type=int, default=1200)
    parser.add_argument("--shards", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.train, args.val, args.test, args.workers) <= 0 or args.output.exists():
        parser.error("参数无效或输出已存在")
    groups = select_games(args.train, args.val, args.test, path=args.parquet, shards=args.shards,
                          eligible=lambda g: not g.policy_validation)
    games = [g for group in groups for g in group]
    jobs = ((i, game, args.seed) for i, game in enumerate(games))
    batches = []
    totals = Counter()

    def consume(stream):
        for i, (rows, stats) in enumerate(stream, 1):
            totals.update(stats)
            if len(rows):
                totals.update(rows=len(rows), matches=1)
                batches.append(rows)
            if i % 100 == 0 or i == len(games):
                print(f"{i}/{len(games)} 场 · {totals['scenarios']} 个局面 · {totals['rows']} 次分叉", flush=True)

    if args.workers == 1:
        _initialize(args.model)
        consume(map(_one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_initialize,
                                 initargs=(args.model,)) as pool:
            consume(pool.map(_one, jobs, chunksize=4))
    if not batches:
        raise RuntimeError("没有采集到立直后局面")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, rows=np.concatenate(batches),
                            metadata=np.array(METADATA), features=np.array(FEATURES),
                            deals=np.array([g.deal for g in games]),
                            config=json.dumps({"seed": args.seed, "splits": list(map(len, groups)),
                                               "source": "houou", "continuation": "guarded", **totals}))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
