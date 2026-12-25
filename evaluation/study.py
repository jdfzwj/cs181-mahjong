"""按牌山种子和座位配对运行完整半庄，隔离价值目标与搜索深度的贡献。

同一组的三名对手均为 Greedy，各实验组立直前的策略相同。
报告整场及触发小局表现、在线耗时和按种子聚类的配对顺位差。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from decision import Greedy, PostRiichi
from decision.choice import ChoiceModel, ChoicePostRiichi, HybridPostRiichi
from decision.model import PlanningModel
from decision.planning import PlanningDiscard, SearchConfig
from simulator import Match

from .benchmark import play_match
from .metrics import summarize

_POLICIES = None
_CONFIG = None
_MODEL = None
_CHOICE = None
_CHOICE_TARGET = "value"


def _prepare(checkpoint: Path, config: SearchConfig, policies: tuple[str, ...], choice_checkpoint: Path | None = None,
             choice_target: str = "value") -> None:
    global _MODEL, _CONFIG, _POLICIES, _CHOICE, _CHOICE_TARGET
    _MODEL = PlanningModel.load(checkpoint)
    _CHOICE = ChoiceModel.load(choice_checkpoint, checkpoint, choice_target) if choice_checkpoint else None
    _CHOICE_TARGET = choice_target
    _CONFIG, _POLICIES = config, policies


def _game(job: tuple[int, int]) -> list[dict]:
    seed, seat = job
    rows = []
    for name in _POLICIES:
        if name == "greedy":
            hero = Greedy()
        elif name == "choice":
            hero = ChoicePostRiichi(_CHOICE)
        elif name.startswith("hybrid"):
            # hybrid-a25-d2 表示深度 2、动作模型权重 0.25。
            _, alpha_text, depth_text = name.split("-")
            alpha = int(alpha_text.removeprefix("a")) / 100
            depth = int(depth_text.removeprefix("d"))
            planner = PlanningDiscard(_MODEL, replace(_CONFIG, depth=depth), "rank")
            hero = HybridPostRiichi(planner, _CHOICE, alpha)
        else:
            objective, suffix = name.split("-d")
            d, _, adjustment = suffix.partition("-")
            config = replace(_CONFIG, depth=int(d), riichi_only=adjustment == "riichi-only")
            hero = PostRiichi(PlanningDiscard(_MODEL, config, objective))
        stats = play_match(Match(seed=seed), hero, [Greedy() for _ in range(3)], hero_seat=seat, detail=True)
        rows.append({"policy": name, "seed": seed, **stats})
    return rows


def paired(rows: dict[str, list[dict]], control: str, experiment: str, *, n: int = 4000) -> dict:
    key = lambda row: (row["seed"], row["hero_seat"])
    a = {key(row): row["hero_rank"] for row in rows[control]}
    b = {key(row): row["hero_rank"] for row in rows[experiment]}
    if a.keys() != b.keys():
        raise RuntimeError("配对对局的种子或座位不一致")
    blocks = defaultdict(list)
    for seed, seat in sorted(a):
        blocks[seed].append(b[seed, seat] - a[seed, seat])
    means = np.array([np.mean(values) for values in blocks.values()])
    rng = np.random.default_rng(181)
    ci = None
    if len(means) > 1:
        draws = means[rng.integers(len(means), size=(n, len(means)))].mean(axis=1)
        ci = list(map(float, np.quantile(draws, [0.025, 0.975])))
    return {"control": control, "experiment": experiment, "mean_rank_change": float(means.mean()),
            "paired_games": len(a), "seed_blocks": len(means), "bootstrap_95_ci": ci}


def report_summary(rows: list[dict]) -> dict:
    times = [t for row in rows for t in row["post_ms"]]
    depths = Counter()
    for row in rows:
        depths.update(row["depths"])
    return {
        "games": len(rows), **summarize(rows),
        "post_latency": {"n": len(times), "p50_ms": float(np.percentile(times, 50)) if times else None,
                         "p95_ms": float(np.percentile(times, 95)) if times else None},
        "depths": dict(depths), "nodes": sum(row["nodes"] for row in rows),
        "pruned": sum(row["pruned"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--choice-model", type=Path, help="可选的反事实动作价值模型")
    parser.add_argument("--choice-target", choices=["value", "net"], default="value",
                        help="动作模型训练目标，value 是半庄顺位效用，net 是本局净得点")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--start", type=int, default=18100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--payments", type=int, default=16)
    parser.add_argument("--nodes", type=int, default=1400)
    parser.add_argument("--budget-ms", type=float)
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--policies", nargs="+", default=["greedy", "points-d1", "rank-d1", "rank-d2"],
                        choices=["greedy", "choice", "hybrid-a10-d2", "hybrid-a25-d2",
                                 "hybrid-a50-d2", "rank-d1-riichi-only",
                                 *(f"{kind}-d{d}" for d in (1, 2, 3) for kind in ("points", "rank"))])
    args = parser.parse_args()
    if min(args.seeds, args.workers) <= 0 or args.start < 0 or args.output.exists():
        parser.error("种子范围和进程数需有效，输出路径需尚未存在")
    if len(set(args.policies)) != len(args.policies):
        parser.error("每个策略只能列一次")
    if any(name == "choice" or name.startswith("hybrid-") for name in args.policies) and not args.choice_model:
        parser.error("choice 和 hybrid 策略需要 --choice-model")
    config = SearchConfig(payment_samples=args.payments, draw_samples=args.draws,
                          budget_ms=args.budget_ms, max_nodes=args.nodes, bounded_prune=not args.no_prune)
    jobs = [(seed, seat) for seed in range(args.start, args.start + args.seeds) for seat in range(4)]
    rows = defaultdict(list)

    def run(results):
        for index, batch in enumerate(results, 1):
            for row in batch:
                rows[row["policy"]].append(row)
            if index % 8 == 0 or index == len(jobs):
                print(f"完成 {index}/{len(jobs)} 组种子和座位", flush=True)

    if args.workers == 1:
        _prepare(args.model, config, tuple(args.policies), args.choice_model, args.choice_target)
        run(map(_game, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_prepare,
                                 initargs=(args.model, config, tuple(args.policies), args.choice_model, args.choice_target)) as executor:
            run(executor.map(_game, jobs))
    pairs = []
    for key in rows:
        if "greedy" in rows and key != "greedy":
            pairs.append(paired(rows, "greedy", key))
        if key == "rank-d1-riichi-only" and "rank-d1" in rows:
            pairs.append(paired(rows, key, "rank-d1"))
        elif key.startswith("rank-"):
            control = key.replace("rank-", "points-", 1)
            if control in rows:
                pairs.append(paired(rows, control, key))
            if key != "rank-d1" and "rank-d1" in rows:
                pairs.append(paired(rows, "rank-d1", key))
    with args.model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    choice_digest = None
    if args.choice_model:
        with args.choice_model.open("rb") as stream:
            choice_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "protocol": "RiichiEnv 雀魂四麻完整半庄 · 对三家 Greedy · 每个种子四席轮换",
        "model_sha256": digest, "choice_model_sha256": choice_digest, "choice_target": args.choice_target,
        "start": args.start, "seeds": args.seeds, "search": asdict(config), "workers": args.workers,
        "policies": {name: report_summary(values) for name, values in rows.items()},
        "paired": pairs, "matches": rows,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    for name, summary in report["policies"].items():
        print(name, "平均顺位", round(summary["hero_mean_rank"], 4),
              "四位率", round(summary["hero_fourth_rate"], 4), "立直后耗时", summary["post_latency"])
    for pair in pairs:
        print(json.dumps(pair, ensure_ascii=False))
    print(f"报告 {args.output}", flush=True)


if __name__ == "__main__":
    main()
