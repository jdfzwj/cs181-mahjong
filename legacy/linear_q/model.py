"""以单局得点训练的线性 Q 策略。"""

from __future__ import annotations

import random
from dataclasses import dataclass

from decision import DiscardPolicy, TurnView
from simulator import Discard

from .encoding import FeatureRows


@dataclass
class LinearQ(DiscardPolicy):
    alpha: float = 0.2
    gamma: float = 0.95
    epsilon: float = 0.0
    training: bool = False
    rng: random.Random | None = None

    def __post_init__(self) -> None:
        self.weights: dict[int, float] = {}
        self.rng = self.rng or random.Random()
        # 同一个学习者可以轮换或同时控制多个座位。每个座位独立结算。
        self._pending: dict[int, tuple[int, list[float], list[list[float]]]] = {}

    def choose(self, view: TurnView) -> Discard:
        features = FeatureRows(view)
        if not self.training:
            return self._pick(view, features)
        seat = view.player
        score = view.game.scores[seat]
        rows = [features.row(action) for action in view.actions]
        self._finish_transition(seat, score, rows)
        chosen = self._pick(view, features)
        self._pending[seat] = (score, features.row(chosen), rows)
        return chosen

    def _finish_transition(self, seat: int, score: int, next_rows) -> None:
        previous = self._pending.pop(seat, None)
        if previous is not None:
            start, features, group = previous
            self.update(features, group, float(score - start), next_rows)

    def on_hand_end(self, seat: int, score: int) -> None:
        self._finish_transition(seat, score, None)

    def _pick(self, view: TurnView, features: FeatureRows) -> Discard:
        pool = view.actions
        if self.training and self.rng.random() < self.epsilon:
            return self.rng.choice(pool)
        best = pool[0]
        best_q = None
        for action in pool:
            value = _dot(self.weights, features.row(action))
            kind = view.kind(action)
            if best_q is None or value > best_q or (value == best_q and kind < view.kind(best)):
                best_q = value
                best = action
        return best

    def update(self, features: list[float], group: list[list[float]], reward: float, nxt: list[list[float]] | None) -> None:
        current = _dot(self.weights, features)
        nxt_q = 0.0 if not nxt else max(_dot(self.weights, row) for row in nxt)
        difference = reward + self.gamma * nxt_q - current
        for index, value in enumerate(features):
            if value:
                self.weights[index] = self.weights.get(index, 0.0) + self.alpha * difference * value / FEATURE_SCALE


FEATURE_SCALE = 10.0


def _dot(weights: dict[int, float], features: list[float]) -> float:
    total = 0.0
    for index, value in enumerate(features):
        if value:
            total += weights.get(index, 0.0) * value / FEATURE_SCALE
    return total
