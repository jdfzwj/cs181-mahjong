"""让受测策略与指定的三名对手打一个半庄，返回该场的成绩和决策耗时。

play_match 只计时受测策略的 react 调用。对手打出立直宣言牌时记录接管小局，
首次收到本家行动请求时补充局势分组，后续本家行动计入决策次数。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from time import perf_counter_ns

from decision.events import CALL_ACTIONS
from decision.state import TurnView
from simulator import Choice, Discard, Match, Policy, Position

from .metrics import match_metrics, tags


class TimedPolicy:
    def __init__(self, agent: Policy):
        self.agent = agent
        self.ms: list[float] = []
        self.post: list[dict | None] = []
        self.post_ms: list[float] = []
        self.search_nodes = 0
        self.action_types: Counter[str] = Counter()
        self._current = None

    @staticmethod
    def _hand_record():
        return {"tags": {}, "decisions": 0, "decision_windows": {},
                "risk_survival": 1.0, "risk_decisions": 0}

    def on_riichi_discarded(self, actor: int) -> None:
        callback = getattr(self.agent, "on_riichi_discarded", None)
        if callback is not None:
            callback(actor)
            if self._current is None and getattr(self.agent, "active", False):
                self._current = self._hand_record()

    def react(self, position: Position) -> Choice:
        start = perf_counter_ns()
        action = self.agent.react(position)
        self.ms.append((perf_counter_ns() - start) / 1e6)
        if getattr(self.agent, "active", False):
            if isinstance(action, Discard):
                name = "riichi" if action.riichi else "discard"
            else:
                name = str(action.action_type).split(".")[-1].lower()
            self.action_types[name] += 1
            self.post_ms.append(self.ms[-1])
            if self._current is None:
                self._current = self._hand_record()
            if not self._current["decisions"]:
                self._current["tags"] = tags(TurnView.from_position(position))
            self._current["decisions"] += 1
            windows = self._current["decision_windows"]
            if position.live_count <= 0:
                windows.setdefault("末张", Counter())[name] += 1
            if any(getattr(candidate, "action_type", None) in CALL_ACTIONS for candidate in position.actions):
                windows.setdefault("可鸣牌", Counter())[name] += 1
            strategy = getattr(self.agent, "agent", None)
            plan = getattr(strategy, "last_plan", None)
            if plan is not None:
                self.search_nodes += plan.nodes
                if isinstance(action, Discard):
                    estimate = next((item for item in plan.actions if item.action == action), None)
                    if estimate is not None:
                        self._current["risk_survival"] *= 1 - estimate.deal_in
                        self._current["risk_decisions"] += 1
        return action

    def on_hand_end(self, seat: int, score: int) -> None:
        self.post.append(self._current)
        self._current = None
        callback = getattr(self.agent, "on_hand_end", None)
        if callback is not None:
            callback(seat, score)


def play_match(match: Match, agent: Policy, opponents: Sequence[Policy], *, hero_seat: int = 0,
               detail: bool = False) -> dict:
    """其余三家按座位从小到大填入。每次传入新建的半庄和策略实例。"""
    if len(opponents) != 3 or hero_seat not in range(4):
        raise ValueError("需要三名对手，受测座位需为 0 到 3")
    hero = TimedPolicy(agent)
    agents = list(opponents)
    agents.insert(hero_seat, hero)
    start_score = match.scores[hero_seat]
    match.play(agents)
    metrics = match_metrics(match, hero_seat, hero.ms, hero.post, start_score, hero.action_types)
    if detail:
        metrics.update(post_ms=hero.post_ms, nodes=hero.search_nodes)
    return metrics
