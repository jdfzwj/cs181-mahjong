"""对三家 Mortal 配对比较三种弃牌策略在立直接管与全程使用时的效果。"""

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
from riichienv import GameRule

from Mortal.mortal import MortalTeacher
from decision.baseline import Greedy
from decision.model import PlanningModel
from decision.planning import PlanningDiscard, SearchConfig
from simulator import Match

from .batched import Client, parallel
from .benchmark import play_match
from .metrics import summarize
from .mortal_duel import MortalSeat, TakeoverSeat, prefix_digest
from .reports import interval, timing
from .round_one import digest, protocol, save
from .top3 import Top3

POLICIES = ("Rank-D1", "Top3", "Greedy")
SCOPES = ("takeover", "full")
START = 181907001
RANK_CONFIG = SearchConfig(depth=1)


def initialize(endpoints, rank_path, top3, rows, prior):
    global TEACHER, RANK, TOP3, ROWS, PRIOR
    TEACHER = MortalTeacher()
    TEACHER._engine = Client(endpoints.get())
    RANK = PlanningModel.load(rank_path)
    if RANK.leaf is None:
        raise ValueError("Rank-D1 需要首轮训练的 v2 权重")
    TOP3, ROWS, PRIOR = top3, rows, prior


def _policy(name):
    if name == "Rank-D1":
        return PlanningDiscard(RANK, RANK_CONFIG, "rank")
    if name == "Top3":
        return TOP3
    return Greedy()


def _new_match(seed):
    TEACHER.open()
    return Match(seed=seed, rule=GameRule.default_tenhou())


def _play(seed, base, name, scope, seat):
    match = _new_match(seed)
    agent = _policy(name)
    if scope == "takeover":
        agent = TakeoverSeat(match, TEACHER, agent)
    opponents = [MortalSeat(match, TEACHER) for _ in range(3)]
    row = play_match(match, agent, opponents, hero_seat=seat)
    if scope == "takeover":
        # 沿用原 Test 的逐事件配对检查。
        if agent.first_prefix:
            length, _ = agent.first_prefix
            if prefix_digest(base.env.mjai_log[:length]) != agent.first_prefix:
                raise RuntimeError("首次接管前历史不一致")
        elif match.env.mjai_log != base.env.mjai_log:
            raise RuntimeError("未接管场次和对照不一致")
        row.update(takeover_hands=agent.triggered, takeover_ms=agent.times, depths=agent.depths)
    else:
        row["reaches"] = sum(
            event["type"] == "reach_accepted" and event["actor"] == seat
            for event in match.env.mjai_log
        )
    return dict(row, seed=seed, control_rank=base.env.ranks()[seat], control_score=base.scores[seat])


def run_seed(seed):
    base = _new_match(seed)
    base.play([MortalSeat(base, TEACHER) for _ in range(4)])
    control = base.env.ranks(), base.scores
    path = ROWS / f"{seed}.json"
    rows = json.loads(path.read_text()) if path.exists() else {}
    if PRIOR is not None and "takeover/Rank-D1" not in rows:
        cached = json.loads((PRIOR / "rows" / f"{seed}.json").read_text())
        if (len(cached) != 4 or [r["hero_seat"] for r in cached] != list(range(4))
                or any(r["seed"] != seed or r["control_rank"] != control[0][seat]
                       or r["control_score"] != control[1][seat] for seat, r in enumerate(cached))):
            raise RuntimeError(f"原 Test 的 Mortal 对照不一致 {seed=}")
        rows["takeover/Rank-D1"] = cached
        save(path, rows)
    for scope in SCOPES:
        for name in POLICIES:
            key = f"{scope}/{name}"
            if key in rows:
                continue
            try:
                rows[key] = [_play(seed, base, name, scope, seat) for seat in range(4)]
            except Exception as exc:
                raise RuntimeError(f"对局失败 {seed=} {key=}") from exc
            save(path, rows)
    return seed


def collect(directory, seeds):
    groups = defaultdict(list)
    cells = {f"{scope}/{name}" for scope in SCOPES for name in POLICIES}
    for seed in seeds:
        block = json.loads((directory / f"{seed}.json").read_text())
        if block.keys() != cells:
            raise RuntimeError(f"缺少对照单元 {seed=}")
        common = None
        for key, rows in block.items():
            control = [(r["hero_seat"], r["control_rank"], r["control_score"]) for r in rows]
            if ([r["hero_seat"] for r in rows] != list(range(4))
                    or sorted(r["control_rank"] for r in rows) != [1, 2, 3, 4]
                    or any(r["seed"] != seed for r in rows)
                    or common is not None and control != common):
                raise RuntimeError(f"配对控制或座位有误 {seed=} {key=}")
            common = control
            groups[key].extend(rows)
    return groups


def paired(left, right, field):
    seeds = [r["seed"] for r in left]
    delta = np.fromiter(
        (field(a) - field(b) for a, b in zip(left, right, strict=True)), dtype=float,
    )
    return interval(delta, np.ones(len(delta)), seeds)


def aggregate(groups):
    cells = {}
    for key, rows in groups.items():
        stats = summarize(rows)
        stats["first_rate"] = stats["hero_wins"] / len(rows)
        stats["rank_vs_mortal"] = interval(
            np.array([r["hero_rank"] - r["control_rank"] for r in rows]),
            np.ones(len(rows)), [r["seed"] for r in rows],
        )
        if key.startswith("takeover/"):
            triggered = sum(r["takeover_hands"] for r in rows)
            ms = [t for r in rows for t in r["takeover_ms"]]
            stats["takeover"] = dict(
                hands=triggered, rate=triggered / stats["hero_hands"], **timing(ms, {}),
            )
        else:
            stats["riichi_rate"] = sum(r["reaches"] for r in rows) / stats["hero_hands"]
        cells[key] = stats
    differences = {}
    for scope in SCOPES:
        for i, left in enumerate(POLICIES):
            for right in POLICIES[i + 1:]:
                k1, k2 = f"{scope}/{left}", f"{scope}/{right}"
                differences[f"{k1} - {k2}"] = paired(groups[k1], groups[k2], lambda row: row["hero_rank"])
    for name in POLICIES:
        k1, k2 = f"full/{name}", f"takeover/{name}"
        differences[f"{k1} - {k2}"] = paired(groups[k1], groups[k2], lambda row: row["hero_rank"])
    return dict(cells=cells, rank_differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=Path, default=Path("data/r1-fit/planning.json.gz"))
    parser.add_argument("--top3", type=Path, default=Path("data/models/top3-70e11de.pt"))
    parser.add_argument("--root", type=Path, default=Path("data/scope-comparison"))
    parser.add_argument("--start", type=int, default=START)
    parser.add_argument("--seeds", type=int, default=256)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--reuse-rank-test", type=Path, help="同一模型和种子的首轮 Test 目录")
    args = parser.parse_args()
    if args.start < 0 or args.seeds < 2 or args.workers < 1:
        parser.error("要求非负起始种子、至少两个种子和正数进程数")

    seeds = list(range(args.start, args.start + args.seeds))
    model_hash = digest(args.rank)
    current_protocol = protocol()
    prior = args.reuse_rank_test
    if prior is not None:
        old_manifest = json.loads((prior / "manifest.json").read_text())
        expected = dict(model=model_hash, phase="test", names=["Mortal", "Rank-D1"], limit=None,
                        device=args.device, workers=args.workers)
        frozen = json.loads((prior.parent / "frozen.json").read_text())
        if (any(old_manifest.get(k) != v for k, v in expected.items())
                or not set(map(str, seeds)).issubset(old_manifest["jobs"])
                or frozen["winner"] != "Rank-D1" or frozen["model"] != model_hash
                or frozen["protocol"] != current_protocol):
            parser.error("首轮 Test 的权重、推理配置或配对种子不符")

    here = Path(__file__).resolve().parent
    forest = os.environ.get("CS181_FOREST")
    setup = dict(
        seeds=seeds, workers=args.workers, device=args.device, rules="tenhou",
        rank=model_hash, top3=digest(args.top3),
        prior=digest(prior / "manifest.json") if prior is not None else None,
        forest=digest(Path(forest)) if forest else None,
        versions={name: version(name) for name in ("riichienv", "numpy", "torch")},
        protocol=current_protocol,
        sources={name: digest(here / name) for name in (
            "scope_comparison.py", "top3.py", "benchmark.py", "metrics.py", "slices.py", "reports.py",
        )},
    )
    directory = args.root / "rows"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = args.root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != setup:
        parser.error("缓存配置不一致，请选择新的目录")
    save(manifest, setup)
    todo = []
    for seed in seeds:
        path = directory / f"{seed}.json"
        if not path.exists() or len(json.loads(path.read_text())) < len(POLICIES) * len(SCOPES):
            todo.append(seed)
    print(f"剩余 {len(todo)} / {len(seeds)} 个种子", flush=True)
    if todo:
        top3 = Top3.load(args.top3)
        started = monotonic()
        work = parallel(todo, run_seed, initialize, (args.rank, top3, directory, prior), args.workers, args.device)
        for i, seed in enumerate(work, 1):
            if i <= 3 or i % 10 == 0 or i == len(todo):
                print(f"{i} / {len(todo)} 种子完成 | {seed} | {monotonic() - started:.1f} s", flush=True)
    summary = aggregate(collect(directory, seeds))
    summary.update(games_per_cell=4 * len(seeds), seeds=len(seeds), manifest=setup)
    save(args.root / "report.json", summary)


if __name__ == "__main__":
    main()
