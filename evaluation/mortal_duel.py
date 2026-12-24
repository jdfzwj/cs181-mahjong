"""让一个受测策略与三家 Mortal S42 打完整半庄，报告每场成绩和总体表现。

play 运行单场对战。命令行通过 --policy 指定策略类或工厂，逐场递增种子并轮换受测座位。
用 --output 将报告写入新的 JSON 文件。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from importlib import import_module
from pathlib import Path

from Mortal.mortal import MortalTeacher
from simulator import Choice, Match, Policy, Position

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
        "--policy", default="decision:Greedy", help="策略类或工厂函数，格式为 模块:名称"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="加载 Torch 策略的 state_dict，或作为 checkpoint 参数传给工厂",
    )
    parser.add_argument("--output", type=Path, help="可选的 JSON 报告路径，默认只打印")
    parser.add_argument("--policy-options", default="{}", help="传给策略工厂的 JSON 关键字参数")
    parser.add_argument("--games", type=int, default=4, help="半庄数。座位依次轮换")
    parser.add_argument("--start", type=int, default=18100)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.games < 1 or args.start < 0:
        parser.error("半庄数需为正数，起始种子需非负")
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
    for index in range(args.games):
        seed = args.start + index
        seat = index % 4
        agent = build_policy(factory, args.checkpoint, **options)
        row = play(agent, seed=seed, hero_seat=seat, teacher=teacher)
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {
        "protocol": "受测策略对三家 Mortal S42。RiichiEnv 雀魂四麻半庄，逐场轮换座位。",
        "policy": args.policy,
        "policy_options": options,
        "mortal_device": args.device,
        "model_sha256": model_hash,
        "games": rows,
        **summarize(rows),
        "note": "小样本用于先检查引擎与模型实战兼容并观察结果，不代表强度结论。",
    }
    result = json.dumps(report, ensure_ascii=False, indent=2)
    print(result, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")
        print(f"结果保存在 {args.output}", flush=True)


if __name__ == "__main__":
    main()
