"""四家 Mortal S42 开局，比较原席位与单家立直后接管该席位的完整半庄结果。

play 保留自定义策略整场对战接口。命令行默认运行配对接管，每个种子轮换四席。
用 --output 将报告写入新的 JSON 文件。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from riichienv import Action, ActionType, GameRule

from Mortal.mortal import MortalTeacher
from decision import TurnView
from simulator import Choice, Discard, Match, Policy, Position

from .benchmark import play_match
from .metrics import summarize


class MortalSeat:
    """从 Match 取得当前座位的隔离观测，MortalTeacher 为四席维护独立会话。"""

    def __init__(self, match: Match, teacher: MortalTeacher):
        self.match = match
        self.teacher = teacher

    def react(self, position: Position) -> Choice:
        obs = self.match.observations[position.player]
        return self.teacher.choose(obs, position.actions)


class TakeoverSeat(MortalSeat):
    """记录每局的接管点。若指定实验策略，仅替换本家的主动弃牌。"""

    def __init__(self, match: Match, teacher: MortalTeacher, agent: Policy | None):
        super().__init__(match, teacher)
        self.agent = agent
        self.active = False
        self.times = []
        self.depths = []
        self.threats = []
        self.triggered = 0
        self.first_prefix = None

    def react(self, position: Position) -> Choice:
        seat = position.player
        if not position.discards or not position.history.accepted:
            return super().react(position)
        view = TurnView.from_position(position)
        if not view.post_riichi_choice or (not self.active and position.history.accepted.bit_count() != 1):
            return super().react(position)
        chosen = None
        if any(isinstance(a, Action) and a.action_type in (ActionType.TSUMO, ActionType.ANKAN, ActionType.KAKAN)
               for a in position.actions):
            chosen = super().react(position)
            if not isinstance(chosen, Discard):
                return chosen
            if chosen.riichi:
                # 宣言已送入会话，不能再用实验策略撤回。
                return chosen
        elif self.agent is not None:
            self.teacher.observe(self.match.observations[seat], act=False)
        if not self.active:
            self.triggered += 1
            self.active = True
            if self.first_prefix is None:
                self.first_prefix = prefix_digest(self.match.env.mjai_log)
        if self.agent is None:
            return chosen if chosen is not None else super().react(position)
        begin = perf_counter_ns()
        action = self.agent.choose(view) if hasattr(self.agent, "choose") else self.agent.react(position)
        self.times.append((perf_counter_ns() - begin) / 1e6)
        plan = getattr(self.agent, "last_plan", None)
        if plan:
            self.depths.append(plan.depth)
        self.threats.append(position.history.accepted.bit_count())
        if isinstance(action, Discard) and action.riichi:
            self.teacher.declare(seat, act=False)
        return action

    def on_hand_end(self, seat: int, score: int):
        self.active = False
        callback = getattr(self.agent, "on_hand_end", None)
        if callback:
            callback(seat, score)


def prefix_digest(events):
    return len(events), hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()


def paired_game(teacher, seed, make):
    teacher.open()
    base = Match(seed=seed, rule=GameRule.default_tenhou())
    base.play([MortalSeat(base, teacher) for _ in range(4)])
    ranks = base.env.ranks()
    rows = []
    for seat in range(4):
        teacher.open()
        match = Match(seed=seed, rule=GameRule.default_tenhou())
        hero = TakeoverSeat(match, teacher, make())
        row = play_match(match, hero, [MortalSeat(match, teacher) for _ in range(3)], hero_seat=seat)
        if hero.first_prefix:
            length, _ = hero.first_prefix
            if prefix_digest(base.env.mjai_log[:length]) != hero.first_prefix:
                raise RuntimeError(f"接管前两组未对齐 {seed=} {seat=}")
        elif match.env.mjai_log != base.env.mjai_log:
            raise RuntimeError("未接管场次与四家 Mortal 对局不一致")
        rows.append({**row, "seed": seed, "control_rank": ranks[seat], "control_score": base.scores[seat],
                     "takeover_hands": hero.triggered, "takeover_ms": hero.times, "depths": hero.depths})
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
    match = Match(seed=seed)
    opponents = [MortalSeat(match, teacher) for _ in range(3)]
    stats = play_match(match, agent, opponents, hero_seat=hero_seat)
    return {
        "seed": seed,
        **stats,
        "mortal_ranks": [rank for seat, rank in enumerate(stats["ranks"]) if seat != hero_seat],
        "mortal_events": [len(events) for events in teacher.history],
    }


def build_policy(factory: Callable[..., Policy], checkpoint: Path | None, **options) -> Policy:
    """无参 Torch 策略类直接读取 state_dict，其他权重格式交由自定义工厂处理。"""
    import torch

    if isinstance(factory, type) and issubclass(factory, torch.nn.Module):
        model = factory(**options)
        if checkpoint is not None:
            model.load_state_dict(
                torch.load(checkpoint, map_location="cpu", weights_only=True)
            )
        return model.eval()
    return factory(**options) if checkpoint is None else factory(checkpoint=checkpoint, **options)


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
        options = json.loads(args.policy_options)
    except json.JSONDecodeError as exc:
        parser.error(f"无法解析 --policy-options，{exc}")
    if not isinstance(options, dict) or "checkpoint" in options:
        parser.error("--policy-options 必须为 JSON 对象。权重路径使用 --checkpoint")
    module, _, name = args.policy.partition(":")
    if not module or not name.isidentifier():
        parser.error("--policy 需为 模块:名称，例如 decision:Greedy")
    try:
        factory = getattr(import_module(module), name)
    except (ImportError, AttributeError) as exc:
        parser.error(f"无法导入 {args.policy}，{exc}")
    if not callable(factory):
        parser.error("--policy 必须指向策略类或工厂函数")
    if args.output is not None and args.output.exists():
        parser.error(f"报告路径已存在 {args.output}")
    model_hash = None
    if args.checkpoint is not None:
        if not args.checkpoint.is_file():
            parser.error(f"找不到权重文件 {args.checkpoint}")
        with args.checkpoint.open("rb") as stream:
            model_hash = hashlib.file_digest(stream, "sha256").hexdigest()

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
        "protocol": "四家 Mortal S42 开局。单家立直后固定一席接管主动弃牌，逐局重置。每种子四席轮换。",
        "control_mean_rank": 2.5, "control_fourth_rate": 0.25, "seed_blocks": len(delta),
        "rank_change": float(delta.mean()), "bootstrap_95_ci": ci,
        "takeover": {"hands": sum(r["takeover_hands"] for r in rows), "decisions": len(times),
                     "p50_ms": float(np.median(times)) if times else None,
                     "p95_ms": float(np.percentile(times, 95)) if times else None},
        "policy": args.policy,
        "policy_options": options,
        "mortal_device": args.device,
        "model_sha256": model_hash,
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
