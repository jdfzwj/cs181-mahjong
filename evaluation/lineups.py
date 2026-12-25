"""由指定模型接管本家弃牌，在相同 Mortal 开局下比较四种对手阵容。"""

import argparse
from itertools import permutations
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
from riichienv import GameRule

from Mortal.mortal import MortalTeacher
from decision import Greedy
from simulator import Discard, Match, Policy

from .batched import Client, parallel
from .benchmark import play_match
from .mortal_duel import MortalSeat, TakeoverSeat
from .policies import policy_options, resolve_factory
from .reports import interval, save, timing
from .top3 import Top3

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


def initialize(endpoints, policy_loader, checkpoint, options, top3, directory):
    global TEACHER, MAKE_HERO, TOP3, DIRECTORY
    loader = resolve_factory(policy_loader)
    if checkpoint is not None:
        options = {**options, "checkpoint": checkpoint}
    MAKE_HERO = loader(**options)
    if not callable(MAKE_HERO):
        raise TypeError("本家策略加载器必须返回一个无参策略工厂")
    TEACHER = MortalTeacher()
    TEACHER._engine = Client(endpoints.get())
    TOP3, DIRECTORY = top3, directory


def opponent_order(lineup, index, seat):
    # 每六个种子，受测席的每个相对位置各遇到两次同一混合桌对手。
    if lineup == "mixed":
        return MIXED_ORDERS[(index + seat) % len(MIXED_ORDERS)]
    return LINEUPS[lineup]


def opponent(match, teacher, hero, name, top3):
    if name == "Mortal":
        return MortalSeat(match, teacher)
    if name == "Top3":
        return SwitchingOpponent(match, teacher, hero, top3)
    if name == "Greedy":
        return SwitchingOpponent(match, teacher, hero, Greedy())
    raise ValueError(f"未知对手策略 {name}")


def record(stats, hero, order):
    fields = ("hero_seat", "hero_rank", "hero_score", "hands", "wins", "deal_ins")
    return {**{k: stats[k] for k in fields}, "opponents": order,
            "switch_hands": hero.triggered, "switch_ms": hero.times}


def play(seed: int, seat: int, order: tuple[str, ...], agent: Policy, *, teacher: MortalTeacher, top3: Top3):
    """以指定策略作为本家的接管模型，完成一个座次和阵容的半庄。"""
    if not callable(getattr(agent, "react", None)):
        raise TypeError("本家策略必须实现 react(position)")
    teacher.open()
    match = Match(seed=seed, rule=GameRule.default_tenhou())
    hero = TakeoverSeat(match, teacher, agent)
    assignments = {(seat + offset) % 4: rival for offset, rival in enumerate(order, 1)}
    opponents = [opponent(match, teacher, hero, rival, top3) for _, rival in sorted(assignments.items())]
    stats = play_match(match, hero, opponents, hero_seat=seat)
    prefix = hero.first_prefix
    opening = (prefix is not None, prefix if prefix is not None else match.env.mjai_log)
    return record(stats, hero, order), opening


def run_seed(job):
    index, seed = job
    rows = {lineup: [] for lineup in LINEUPS}
    for seat in range(4):
        reference = None
        for lineup in LINEUPS:
            order = opponent_order(lineup, index, seat)
            try:
                row, opening = play(seed, seat, order, MAKE_HERO(), teacher=TEACHER, top3=TOP3)
            except Exception as exc:
                raise RuntimeError(f"对局失败 {seed=} {seat=} {lineup=}") from exc
            if reference is None:
                reference = opening
            elif opening != reference:
                raise RuntimeError(f"接管前记录不一致 {seed=} {seat=} {lineup=}")
            rows[lineup].append(row)
    save(DIRECTORY / f"{seed}.json", rows)
    return seed


def lineup_stats(rows, seeds):
    n = len(rows)
    ranks = np.array([row["hero_rank"] for row in rows])
    rank = interval(ranks, np.ones(n), seeds)
    hands = sum(row["hands"] for row in rows)
    switch_hands = sum(row["switch_hands"] for row in rows)
    return dict(
        mean_rank=rank["delta"], rank_ci95=rank["ci95"],
        fourth_rate=float(np.mean(ranks == 4)),
        mean_score=sum(row["hero_score"] for row in rows) / n,
        win_rate=sum(row["wins"] for row in rows) / hands,
        deal_in_rate=sum(row["deal_ins"] for row in rows) / hands,
        hands=hands, switch_hands=switch_hands, switch_rate=switch_hands / hands,
        timing=timing([ms for row in rows for ms in row["switch_ms"]], {}),
    )


def aggregate(directory, jobs):
    groups = {lineup: [] for lineup in LINEUPS}
    for index, seed in jobs:
        block = json.loads((directory / f"{seed}.json").read_text())
        if block.keys() != LINEUPS.keys():
            raise RuntimeError(f"对手阵容不完整 {seed=}")
        for lineup, rows in block.items():
            if ([row["hero_seat"] for row in rows] != list(range(4))
                    or any(tuple(row["opponents"]) != opponent_order(lineup, index, seat)
                           for seat, row in enumerate(rows))):
                raise RuntimeError(f"本家座位或对手次序不一致 {seed=} {lineup=}")
            groups[lineup].extend(rows)
    seeds = np.repeat([seed for _, seed in jobs], 4)
    return {lineup: lineup_stats(rows, seeds) for lineup, rows in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-loader", required=True, help="本家策略加载器 模块:名称，返回无参策略工厂")
    parser.add_argument("--checkpoint", "--model", type=Path, help="交给本家策略加载器的权重路径")
    parser.add_argument("--policy-options", default="{}", help="本家策略加载器的 JSON 关键字参数")
    parser.add_argument("--top3", type=Path, default=Path("data/models/top3-70e11de.pt"))
    parser.add_argument("--root", type=Path, default=Path("data/lineups"))
    parser.add_argument("--start", type=int, default=181908001)
    parser.add_argument("--seeds", type=int, default=24, help="正式比较用 6 的倍数，默认 24")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.start < 0 or args.seeds < 2 or args.workers < 1:
        parser.error("需要非负起始种子、至少两个种子和正数进程数")
    try:
        options = policy_options(args.policy_options)
        resolve_factory(args.policy_loader)
    except (ValueError, ImportError, AttributeError, TypeError) as exc:
        parser.error(str(exc))

    jobs = list(enumerate(range(args.start, args.start + args.seeds)))
    hero = dict(loader=args.policy_loader, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                options=options)
    setup = dict(
        seeds=[seed for _, seed in jobs], workers=args.workers, device=args.device, rules="tenhou",
        hero=hero, top3=str(args.top3),
        lineups={name: list(order) for name, order in LINEUPS.items()},
        forest=os.environ.get("CS181_FOREST"),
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
        worker_args = (args.policy_loader, args.checkpoint, options, Top3.load(args.top3), directory)
        work = parallel(todo, run_seed, initialize,
                        worker_args, args.workers, args.device)
        for i, seed in enumerate(work, 1):
            print(f"{i}/{len(todo)} 种子完成，{seed}，{monotonic() - started:.1f} 秒", flush=True)
    result = dict(games_per_lineup=4 * len(jobs), lineups=aggregate(directory, jobs), manifest=setup)
    save(args.root / "report.json", result)


if __name__ == "__main__":
    main()
