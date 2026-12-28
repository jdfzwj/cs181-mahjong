"""四家 Mortal S42 开局，比较原席位与对手立直后接管该席位的完整半庄结果。

play 保留自定义策略整场对战接口。命令行默认运行配对接管，每个种子轮换四席。
用 --output 将报告写入新的 JSON 文件。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from riichienv import GameRule

from opponents.mortal import MortalSeat, MortalTeacher
from simulator import Match, Policy

from .benchmark import play_match
from .metrics import summarize
from .policies import build_policy, policy_options, resolve_factory
from .takeover import TakeoverSeat


def paired_game(teacher, seed, make):
    teacher.open()
    base = Match(seed=seed, rule=GameRule.default_tenhou())
    base.play([MortalSeat(base, teacher) for _ in range(4)])
    ranks = base.env.ranks()
    prefix = base.public_trace()
    rows = []
    for seat in range(4):
        teacher.open()
        match = Match(seed=seed, rule=GameRule.default_tenhou())
        hero = TakeoverSeat(match, teacher, make(), seat=seat)
        row = play_match(match, hero, [MortalSeat(match, teacher) for _ in range(3)], hero_seat=seat)
        if hero.first_prefix is not None:
            if prefix[:len(hero.first_prefix)] != hero.first_prefix:
                raise RuntimeError(f"接管前两组未对齐 {seed=} {seat=}")
        elif match.public_trace() != prefix:
            raise RuntimeError("未接管场次与四家 Mortal 对局不一致")
        rows.append({**row, "seed": seed, "control_rank": ranks[seat], "control_score": base.scores[seat],
                     "takeover_hands": hero.triggered, "takeover_ms": hero.times})
    return rows


def play(
    agent: Policy,
    *,
    seed: int = 18100,
    hero_seat: int = 0,
    teacher: MortalTeacher | None = None,
) -> dict:
    """打一场并返回统计，不写文件。传入同一 teacher 可复用权重，每场重置四席会话。"""
    if hero_seat not in range(4) or seed < 0:
        raise ValueError("座位需为 0 到 3，种子需非负")
    if not callable(getattr(agent, "react", None)):
        raise TypeError("受测策略必须实现 react(position)")
    if teacher is None:
        teacher = MortalTeacher()
    teacher.open()
    match = Match(seed=seed, rule=GameRule.default_tenhou())
    opponents = [MortalSeat(match, teacher) for _ in range(3)]
    stats = play_match(match, agent, opponents, hero_seat=hero_seat)
    return {
        "seed": seed,
        **stats,
        "mortal_ranks": [rank for seat, rank in enumerate(stats["ranks"]) if seat != hero_seat],
        "mortal_events": [len(events) for events in teacher.history],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", required=True, help="策略类或工厂函数，格式为 模块:名称"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="加载 Torch 策略的 state_dict，或作为 checkpoint 参数传给工厂",
    )
    parser.add_argument("--output", type=Path, help="可选的 JSON 报告路径，默认只打印")
    parser.add_argument("--policy-options", default="{}", help="传给策略工厂的 JSON 关键字参数")
    parser.add_argument("--games", type=int, default=4, help="受测半庄数，每个种子轮换四席")
    parser.add_argument("--start", type=int, default=18100)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.games < 1 or args.games % 4 or args.start < 0:
        parser.error("半庄数需为 4 的正整数倍，起始种子需非负")
    try:
        options = policy_options(args.policy_options)
        factory = resolve_factory(args.policy)
    except (ValueError, ImportError, AttributeError, TypeError) as exc:
        parser.error(str(exc))
    if args.output is not None and args.output.exists():
        parser.error(f"报告路径已存在 {args.output}")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"找不到权重文件 {args.checkpoint}")

    import torch

    torch.set_num_threads(1)
    teacher = MortalTeacher(device=args.device)
    rows = []
    for seed in range(args.start, args.start + args.games // 4):
        batch = paired_game(teacher, seed, lambda: build_policy(factory, args.checkpoint, **options))
        rows.extend(batch)
        print(seed, [row["hero_rank"] for row in batch], sum(row["takeover_hands"] for row in batch), flush=True)
    times = [t for row in rows for t in row["takeover_ms"]]
    delta = np.array([row["hero_rank"] - row["control_rank"] for row in rows]).reshape(-1, 4).mean(axis=1)
    ci = None
    if len(delta) > 1:
        bootstrap = np.random.default_rng(181).choice(delta, size=(4000, len(delta))).mean(axis=1)
        ci = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    report = {
        "protocol": "四家 Mortal S42 开局。首名对手打出立直宣言牌后接管，逐局重置。每种子四席轮换。",
        "control_mean_rank": 2.5, "control_fourth_rate": 0.25, "seed_blocks": len(delta),
        "rank_change": float(delta.mean()), "bootstrap_95_ci": ci,
        "takeover": {"hands": sum(r["takeover_hands"] for r in rows), "decisions": len(times),
                     "p50_ms": float(np.median(times)) if times else None,
                     "p95_ms": float(np.percentile(times, 95)) if times else None},
        "policy": args.policy,
        "policy_options": options,
        "mortal_device": args.device,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "games": rows,
        **summarize(rows),
        "note": "小样本用于先检查引擎与模型实战兼容并观察结果，不代表强度结论。",
    }
    result = json.dumps(report, ensure_ascii=False, indent=2)
    print({k: report[k] for k in ("hero_mean_rank", "hero_fourth_rate", "bootstrap_95_ci", "takeover")})
    if args.output is not None:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")
        print(f"结果保存在 {args.output}", flush=True)


if __name__ == "__main__":
    main()
