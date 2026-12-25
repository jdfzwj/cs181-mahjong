"""用相同的 Mortal 开局配对比较四种立直后对手阵容，打完每场半庄。"""

import argparse
from importlib.metadata import version
from itertools import permutations
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
from riichienv import GameRule

from Mortal.mortal import MortalTeacher
from decision import Greedy
from decision.model import PlanningModel
from simulator import Discard, Match

from .batched import Client, parallel
from .benchmark import play_match
from .continuation import config, strategy
from .metrics import match_metrics
from .mortal_duel import MortalSeat, TakeoverSeat
from .reports import interval, timing
from .round_one import digest, protocol, save
from .top3 import Top3

HEROES = ("Mortal", "Rank-D1", "Top3", "Greedy")
LINEUPS = {
    "mortal": ("Mortal",) * 3,
    "top3": ("Top3",) * 3,
    "greedy": ("Greedy",) * 3,
    "mixed": ("Mortal", "Top3", "Greedy"),
}
MIXED_ORDERS = tuple(permutations(LINEUPS["mixed"]))


class SwitchingOpponent(MortalSeat):
    """本家接管后改用指定对手策略，同时持续同步本席的 Mortal 会话。"""

    def __init__(self, match, teacher, hero, agent):
        super().__init__(match, teacher)
        self.hero, self.agent = hero, agent

    def react(self, position):
        if not self.hero.active:
            return super().react(position)
        seat = position.player
        self.teacher.observe(self.match.observations[seat], act=False)
        action = self.agent.react(position)
        if isinstance(action, Discard) and action.riichi:
            self.teacher.declare(seat, act=False)
        return action


def initialize(endpoints, checkpoint, top3, directory):
    global TEACHER, MODEL, TOP3, DIRECTORY
    TEACHER = MortalTeacher()
    TEACHER._engine = Client(endpoints.get())
    MODEL = PlanningModel.load(checkpoint)
    if MODEL.leaf is None:
        raise ValueError("Rank-D1 需要包含叶子价值的 v2 权重")
    TOP3, DIRECTORY = top3, directory


def opponent_order(lineup, index, seat):
    # 每六个种子，受测席的每个相对位置各遇到两次同一混合桌对手。
    if lineup == "mixed":
        return MIXED_ORDERS[(index + seat) % len(MIXED_ORDERS)]
    return LINEUPS[lineup]


def new_match(seed):
    TEACHER.open()
    return Match(seed=seed, rule=GameRule.default_tenhou())


def policy(name):
    if name == "Top3":
        return TOP3
    if name == "Greedy":
        return Greedy()
    return strategy(name, MODEL)


def record(stats, hero, order):
    fields = ("hero_seat", "hero_rank", "hero_score", "hands", "wins", "deal_ins")
    return {**{k: stats[k] for k in fields}, "opponents": order,
            "switch_hands": hero.triggered, "switch_ms": hero.times}


def play(seed, seat, name, order, base, reference):
    match = new_match(seed)
    hero = TakeoverSeat(match, TEACHER, policy(name))
    assignments = {(seat + offset) % 4: rival for offset, rival in enumerate(order, 1)}
    opponents = [MortalSeat(match, TEACHER) if rival == "Mortal"
                 else SwitchingOpponent(match, TEACHER, hero, policy(rival))
                 for _, rival in sorted(assignments.items())]
    stats = play_match(match, hero, opponents, hero_seat=seat)
    if hero.first_prefix != reference.first_prefix:
        raise RuntimeError("首次接管点与四家 Mortal 对照不一致")
    if hero.first_prefix is None and match.env.mjai_log != base.env.mjai_log:
        raise RuntimeError("没有触发接管时，对局必须与四家 Mortal 一致")
    return record(stats, hero, order)


def run_seed(job):
    index, seed = job
    base = new_match(seed)
    references = [TakeoverSeat(base, TEACHER, None) for _ in range(4)]
    base.play(references)
    rows = {lineup: {name: [] for name in HEROES} for lineup in LINEUPS}
    for lineup, cell in rows.items():
        for seat, reference in enumerate(references):
            order = opponent_order(lineup, index, seat)
            for name in HEROES:
                try:
                    if lineup == "mortal" and name == "Mortal":
                        stats = match_metrics(base, seat, [], [None] * len(base.hands), 25000)
                        row = record(stats, reference, order)
                    else:
                        row = play(seed, seat, name, order, base, reference)
                except Exception as exc:
                    raise RuntimeError(f"对局失败 {seed=} {seat=} {lineup=} {name=}") from exc
                cell[name].append(row)
    save(DIRECTORY / f"{seed}.json", rows)
    return seed


def cell_stats(rows):
    n = len(rows)
    hands = sum(row["hands"] for row in rows)
    switch_hands = sum(row["switch_hands"] for row in rows)
    return dict(
        mean_rank=sum(row["hero_rank"] for row in rows) / n,
        fourth_rate=sum(row["hero_rank"] == 4 for row in rows) / n,
        mean_score=sum(row["hero_score"] for row in rows) / n,
        win_rate=sum(row["wins"] for row in rows) / hands,
        deal_in_rate=sum(row["deal_ins"] for row in rows) / hands,
        hands=hands, switch_hands=switch_hands, switch_rate=switch_hands / hands,
        timing=timing([ms for row in rows for ms in row["switch_ms"]], {}),
    )


def aggregate(directory, jobs):
    groups = {lineup: {name: [] for name in HEROES} for lineup in LINEUPS}
    for index, seed in jobs:
        block = json.loads((directory / f"{seed}.json").read_text())
        if block.keys() != LINEUPS.keys():
            raise RuntimeError(f"对手阵容不完整 {seed=}")
        for lineup, cell in block.items():
            if set(cell) != set(HEROES):
                raise RuntimeError(f"本家策略不完整 {seed=} {lineup=}")
            for name, rows in cell.items():
                if ([row["hero_seat"] for row in rows] != list(range(4))
                        or any(tuple(row["opponents"]) != opponent_order(lineup, index, seat)
                               for seat, row in enumerate(rows))):
                    raise RuntimeError(f"本家座位或对手次序不一致 {seed=} {lineup=} {name=}")
                groups[lineup][name].extend(rows)
    seeds = np.repeat([seed for _, seed in jobs], 4)
    result = {}
    for lineup, arms in groups.items():
        ranks = {name: np.array([row["hero_rank"] for row in rows]) for name, rows in arms.items()}
        result[lineup] = dict(
            policies={name: cell_stats(rows) for name, rows in arms.items()},
            rank_differences={
                f"Rank-D1 - {name}": interval(ranks["Rank-D1"] - rank, np.ones(len(seeds)), seeds)
                for name, rank in ranks.items() if name != "Rank-D1"
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/r1-fit/planning.json.gz"))
    parser.add_argument("--top3", type=Path, default=Path("data/models/top3-70e11de.pt"))
    parser.add_argument("--root", type=Path, default=Path("data/lineups"))
    parser.add_argument("--start", type=int, default=181908001)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.start < 0 or args.seeds < 2 or args.workers < 1:
        parser.error("需要非负起始种子、至少两个种子和正数进程数")

    jobs = list(enumerate(range(args.start, args.start + args.seeds)))
    here = Path(__file__).resolve().parent
    forest = os.environ.get("CS181_FOREST")
    setup = dict(
        seeds=[seed for _, seed in jobs], workers=args.workers, device=args.device, rules="tenhou",
        model=digest(args.model), top3=digest(args.top3), search=config("Rank-D1", None),
        forest=digest(Path(forest)) if forest else None,
        versions={name: version(name) for name in ("riichienv", "numpy", "torch")},
        protocol=protocol(), sources={name: digest(here / name) for name in (
            "lineups.py", "top3.py", "benchmark.py", "metrics.py", "slices.py", "reports.py",
        )},
    )
    directory = args.root / "rows"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = args.root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != setup:
        parser.error("缓存配置不同，请使用新的结果目录")
    save(manifest, setup)
    todo = [(index, seed) for index, seed in jobs if not (directory / f"{seed}.json").exists()]
    print(f"剩余 {len(todo)} / {len(jobs)} 个种子", flush=True)
    if todo:
        started = monotonic()
        work = parallel(todo, run_seed, initialize,
                        (args.model, Top3.load(args.top3), directory), args.workers, args.device)
        for i, seed in enumerate(work, 1):
            print(f"{i}/{len(todo)} 种子完成，{seed}，{monotonic() - started:.1f} 秒", flush=True)
    result = dict(games_per_cell=4 * len(jobs), lineups=aggregate(directory, jobs), manifest=setup)
    save(args.root / "report.json", result)


if __name__ == "__main__":
    main()
