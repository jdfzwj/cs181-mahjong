"""完整半庄评价。对手由调用方提供，测量范围仅为受测策略的 react 调用。"""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter_ns

from simulator import Choice, Match, Policy, Position

from .metrics import match_metrics


class TimedPolicy:
    def __init__(self, agent: Policy):
        self.agent = agent
        self.ms: list[float] = []

    def react(self, position: Position) -> Choice:
        start = perf_counter_ns()
        action = self.agent.react(position)
        self.ms.append((perf_counter_ns() - start) / 1e6)
        return action

    def on_hand_end(self, seat: int, score: int) -> None:
        callback = getattr(self.agent, "on_hand_end", None)
        if callback is not None:
            callback(seat, score)


def play_match(match: Match, agent: Policy, opponents: Sequence[Policy], *, hero_seat: int = 0) -> dict:
    """其余三家按座位从小到大填入。每次传入新建的半庄和策略实例。"""
    if len(opponents) != 3 or hero_seat not in range(4):
        raise ValueError("需要三名对手，受测座位需为 0 到 3")
    hero = TimedPolicy(agent)
    agents = list(opponents)
    agents.insert(hero_seat, hero)
    match.play(agents)
    return match_metrics(match, hero_seat, hero.ms)
