"""触发前由四家 Mortal 控制，触发后配对比较四种本家策略与指定桌型。"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import hashlib
from time import monotonic

import numpy as np
from riichienv import GameRule

from opponents.baselines import Greedy
from opponents.mortal import MortalTeacher
from opponents.mortal_batch import Client, parallel
from opponents.top3 import Top3
from simulator import Match, Policy

from .benchmark import play_match
from .metrics import deal_in_risk_calibration, group_hands, interval, timing
from .policies import policy_options, resolve_factory
from .takeover import LineupSeat, TakeoverSeat

BASELINES = ("Mortal", "Top3", "Greedy")
HEROES = ("ECHO", *BASELINES)
LINEUPS = {
    "mortal": ("Mortal", "Mortal", "Mortal"),
    "top3": ("Top3", "Top3", "Top3"),
    "greedy": ("Greedy", "Greedy", "Greedy"),
    "mixed": ("Mortal", "Top3", "Greedy"),
    "echo": ("ECHO", "ECHO", "ECHO"),
}


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def initialize(endpoints, policy_loader, checkpoint, options, top3, directory, lineup):
    global TEACHER, MAKE_HERO, TOP3, DIRECTORY, LINEUP, LINEUP_NAME
    loader = resolve_factory(policy_loader)
    if checkpoint is not None:
        options = {**options, "checkpoint": checkpoint}
    MAKE_HERO = loader(**options)
    if not callable(MAKE_HERO):
        raise TypeError("本家策略加载器必须返回一个无参策略工厂")
    TEACHER = MortalTeacher()
    TEACHER._engine = Client(endpoints.get())
    TOP3, DIRECTORY, LINEUP, LINEUP_NAME = top3, directory, LINEUPS[lineup], lineup


def record(stats, hero, lineup):
    fields = ("hero_seat", "hero_rank", "hero_score", "hands", "wins", "deal_ins")
    switched = stats["post_riichi_hands"]
    if len(switched) != hero.triggered:
        raise RuntimeError("接管事件和接管小局统计不一致")
    row = {**{k: stats[k] for k in fields}, "opponents": lineup,
            "switch_hands": hero.triggered, "switch_ms": hero.times,
            "switch_wins": sum(hand["win"] for hand in switched),
            "switch_deal_ins": sum(hand["deal_in"] for hand in switched),
            "switch_net": sum(hand["net"] for hand in switched),
            "switch_details": switched,
            "action_types": stats.get("action_types", {})}
    if "echo_decisions" in stats:
        row["echo_decisions"] = stats["echo_decisions"]
    return row


def _lineup_agents(seed: int, hero_seat: int, lineup: tuple[str, str, str]):
    if lineup == LINEUPS["mixed"]:
        # 让三种对手在本家左右相对位置间随种子均匀轮换。
        shift = seed % 3
        lineup = lineup[shift:] + lineup[:shift]

    relative_seats = tuple((hero_seat + offset) % 4 for offset in (1, 2, 3))
    name_by_seat = dict(zip(relative_seats, lineup, strict=True))
    agents = []
    for seat in range(4):
        if seat == hero_seat:
            continue
        name = name_by_seat[seat]
        if name == "Mortal":
            agents.append(None)
        elif name == "Top3":
            agents.append(TOP3)
        elif name == "Greedy":
            agents.append(Greedy())
        elif name == "ECHO":
            agents.append(MAKE_HERO())
        else:
            raise ValueError(f"未知对手策略 {name}")
    actual_names = tuple(name_by_seat[seat] for seat in range(4) if seat != hero_seat)
    return agents, actual_names


def play(seed: int, seat: int, agent: Policy | None, *, teacher: MortalTeacher,
         lineup: tuple[str, str, str], record_decisions: bool = False):
    """打一个受测座次的完整半庄。agent 为空时本家由 Mortal 决策。"""
    if agent is not None and not callable(getattr(agent, "react", None)):
        raise TypeError("本家策略必须实现 react(position)")
    teacher.open()
    match = Match(seed=seed, rule=GameRule.default_tenhou())
    hero = TakeoverSeat(match, teacher, agent, seat=seat)
    opponent_models, assigned_lineup = _lineup_agents(seed, seat, lineup)
    opponents = [LineupSeat(match, teacher, model, hero_seat=seat) for model in opponent_models]
    stats = play_match(match, hero, opponents, hero_seat=seat, record_decisions=record_decisions)
    prefix = hero.first_prefix
    opening = (prefix is not None, prefix if prefix is not None else match.public_trace())
    return record(stats, hero, assigned_lineup), opening


def run_seed(seed):
    rows = {name: [] for name in HEROES}
    for seat in range(4):
        reference = None
        echo = MAKE_HERO()
        if echo is None:
            raise TypeError("本家模型工厂须返回策略实例")
        agents = (echo, None, TOP3, Greedy())
        for name, agent in zip(rows, agents, strict=True):
            try:
                row, opening = play(seed, seat, agent, teacher=TEACHER,
                                    lineup=LINEUP, record_decisions=name == "ECHO")
            except Exception as exc:
                raise RuntimeError(f"对局失败 {seed=} {seat=} {name=}") from exc
            if name == "ECHO":
                for decision in row.get("echo_decisions", ()):
                    decision["seed"] = seed
                    decision["lineup"] = LINEUP_NAME
                    decision["opponents"] = list(row["opponents"])
            if reference is None:
                reference = opening
            elif opening != reference:
                raise RuntimeError(f"接管前记录不一致 {seed=} {seat=} {name=}")
            rows[name].append(row)
    save(DIRECTORY / f"{seed}.json", rows)
    return seed


def policy_stats(rows, ranks, seeds):
    n = len(rows)
    rank = interval(ranks, np.ones(n), seeds)
    hands = sum(row["hands"] for row in rows)
    switch_hands = sum(row["switch_hands"] for row in rows)
    switched = [hand for row in rows for hand in row.get("switch_details", ())]
    action_types = Counter()
    windows = {}
    for row in rows:
        action_types.update(row.get("action_types", {}))
        for hand in row.get("switch_details", ()):
            for kind, counts in hand.get("decision_windows", {}).items():
                windows.setdefault(kind, Counter()).update(counts)
    return dict(
        mean_rank=rank["delta"], rank_ci95=rank["ci95"],
        fourth_rate=float(np.mean(ranks == 4)),
        mean_score=sum(row["hero_score"] for row in rows) / n,
        win_rate=sum(row["wins"] for row in rows) / hands,
        deal_in_rate=sum(row["deal_ins"] for row in rows) / hands,
        hands=hands, switch_hands=switch_hands, switch_rate=switch_hands / hands,
        switch_win_rate=sum(row["switch_wins"] for row in rows) / switch_hands if switch_hands else None,
        switch_deal_in_rate=sum(row["switch_deal_ins"] for row in rows) / switch_hands if switch_hands else None,
        switch_mean_net=sum(row["switch_net"] for row in rows) / switch_hands if switch_hands else None,
        switch_deal_in_risk_calibration=deal_in_risk_calibration(switched),
        switch_groups=group_hands([hand for row in rows for hand in row["switch_details"]])
        if all("switch_details" in row for row in rows) else {},
        action_types=dict(action_types),
        decision_windows=windows,
        timing=timing([ms for row in rows for ms in row["switch_ms"]]),
    )


def aggregate(directory, jobs, lineup, names=HEROES, reference_rows=None):
    groups = {name: [] for name in names}
    historical = []
    for seed in jobs:
        block = json.loads((directory / f"{seed}.json").read_text())
        if block.keys() != groups.keys():
            raise RuntimeError(f"本家策略结果不完整 {seed=}")
        for name, rows in block.items():
            if ([row["hero_seat"] for row in rows] != list(range(4))
                    or any(sorted(row["opponents"]) != sorted(LINEUPS[lineup]) for row in rows)):
                raise RuntimeError(f"本家座位或对手不一致 {seed=} {name=}")
            groups[name].extend(rows)
        if reference_rows is not None:
            baseline = json.loads((reference_rows / f"{seed}.json").read_text())
            if isinstance(baseline, dict):
                baseline = baseline["ECHO"]
            if [row["hero_seat"] for row in baseline] != list(range(4)):
                raise ValueError(f"历史本家座位不一致 {seed=}")
            historical.extend(baseline)
    if historical:
        groups["Historical"] = historical
    seeds = np.repeat(jobs, 4)
    ranks = {name: np.array([row["hero_rank"] for row in rows]) for name, rows in groups.items()}
    scores = {name: np.array([row["hero_score"] for row in rows]) for name, rows in groups.items()}
    pairs = [("ECHO", name) for name in groups if name != "ECHO"]
    weights = np.ones(len(seeds))
    return dict(
        policies={name: policy_stats(rows, ranks[name], seeds) for name, rows in groups.items()},
        rank_differences={f"{a} - {b}": interval(ranks[a] - ranks[b], weights, seeds) for a, b in pairs},
        score_differences={f"{a} - {b}": interval(scores[a] - scores[b], weights, seeds) for a, b in pairs},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-loader", required=True, help="本家策略加载器 模块:名称，返回无参策略工厂")
    parser.add_argument("--checkpoint", "--model", type=Path, help="交给本家策略加载器的权重路径")
    parser.add_argument("--policy-options", default="{}", help="本家策略加载器的 JSON 关键字参数")
    parser.add_argument("--lineup", required=True, choices=tuple(LINEUPS),
                        help="触发后使用的三家对手阵容")
    parser.add_argument("--reference-rows", type=Path, help="相同种子与接管规则的历史逐场结果")
    parser.add_argument("--top3", type=Path, default=Path("data/models/top3-70e11de.pt"))
    parser.add_argument("--top3-actions", type=Path, default=Path("data/models/top3-action.json.gz"),
                        help="完整动作 Top3 权重")
    parser.add_argument("--root", type=Path, required=True, help="结果目录")
    parser.add_argument("--start", type=int, default=181908001)
    parser.add_argument("--seeds", type=int, default=24, help="种子数，每个种子轮换四席")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.start < 0 or args.seeds < 1 or args.workers < 1:
        parser.error("需要非负起始种子、至少一个种子和正数进程数")
    try:
        options = policy_options(args.policy_options)
        resolve_factory(args.policy_loader)
    except (ValueError, ImportError, AttributeError, TypeError) as exc:
        parser.error(str(exc))

    jobs = list(range(args.start, args.start + args.seeds))
    root = args.root
    hero = dict(loader=args.policy_loader, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                options=options)
    setup = dict(
        evaluation="full-action-after-opponent-reach-discard",
        seeds=jobs, workers=args.workers, device=args.device, rules="tenhou",
        echo=hero, top3=str(args.top3), top3_actions=str(args.top3_actions) if args.top3_actions else None,
        opponents=list(LINEUPS[args.lineup]), lineup=args.lineup, hero_policies=list(HEROES),
        reference_rows=str(args.reference_rows) if args.reference_rows else None,
        forest=os.environ.get("CS181_FOREST"),
    )
    inputs = {"echo": args.checkpoint, "top3": args.top3, "top3_actions": args.top3_actions}
    setup["weights"] = {}
    for name, path in inputs.items():
        if path is not None:
            with path.open("rb") as stream:
                setup["weights"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    directory = root / "rows"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != setup:
        parser.error("缓存配置不同，请使用新的结果目录")
    save(manifest, setup)
    todo = [seed for seed in jobs if not (directory / f"{seed}.json").exists()]
    print(f"剩余 {len(todo)} / {len(jobs)} 个种子", flush=True)
    if todo:
        started = monotonic()
        worker_args = (args.policy_loader, args.checkpoint, options,
                       Top3.load(args.top3, args.top3_actions), directory, args.lineup)
        work = parallel(todo, run_seed, initialize,
                        worker_args, args.workers, args.device)
        for i, seed in enumerate(work, 1):
            print(f"{i}/{len(todo)} 种子完成，{seed}，{monotonic() - started:.1f} 秒", flush=True)
    result = dict(games_per_policy=4 * len(jobs),
                  **aggregate(directory, jobs, args.lineup, setup["hero_policies"],
                              args.reference_rows), manifest=setup)
    save(root / "report.json", result)


if __name__ == "__main__":
    main()
