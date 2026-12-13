"""完整动作策略和只需实现弃牌选择的策略基类。"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass

from riichienv import Action, ActionType, calculate_shanten

from simulator import Choice, Discard, Position

from .turn import TurnView


class DiscardPolicy(ABC):
    """统一处理和牌、流局、鸣牌和杠。子类只负责从候选中选择弃牌及立直。"""

    @abstractmethod
    def choose(self, view: TurnView) -> Discard: ...

    def react(self, game: Position) -> Choice:
        native = [a for a in game.actions if isinstance(a, Action)]
        for action in native:
            if action.action_type in (ActionType.RON, ActionType.TSUMO, ActionType.KYUSHU_KYUHAI):
                return action
        if not game.discards:
            return _answer(game, native)
        if native and (kan := _kan_action(game, native)) is not None:
            return kan
        return self.choose(TurnView(game, game.player, game.discards))


class RandomPolicy:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def react(self, game: Position) -> Choice:
        return self.rng.choice(game.actions)


class Greedy(DiscardPolicy):
    def choose(self, view: TurnView) -> Discard:
        return view.greedy()


class Expectimax(DiscardPolicy):
    def choose(self, view: TurnView) -> Discard:
        return view.search()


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
        if not self.training:
            return self._pick(view)
        seat = view.player
        score = view.game.scores[seat]
        rows = [view.features(action) for action in view.actions]
        self._finish_transition(seat, score, rows)
        chosen = self._pick(view)
        self._pending[seat] = (score, view.features(chosen), rows)
        return chosen

    def _finish_transition(self, seat: int, score: int, next_rows) -> None:
        previous = self._pending.pop(seat, None)
        if previous is not None:
            start, features, group = previous
            self.update(features, group, float(score - start), next_rows)

    def on_hand_end(self, seat: int, score: int) -> None:
        self._finish_transition(seat, score, None)

    def _pick(self, view: TurnView) -> Discard:
        pool = view.actions
        if self.training and self.rng.random() < self.epsilon:
            return self.rng.choice(pool)
        best = pool[0]
        best_q = None
        for action in pool:
            value = _dot(self.weights, view.features(action))
            kind = view.kind(action)
            if best_q is None or value > best_q or (value == best_q and kind < view.kind(best)):
                best_q = value
                best = action
        return best

    def learn(self, shown: list[float], others: list[list[float]]) -> None:
        margin = 1.0
        for row in others:
            gap = _dot(self.weights, shown) - _dot(self.weights, row)
            if gap >= margin:
                continue
            step = self.alpha * (margin - gap)
            for index, value in enumerate(shown):
                if value:
                    self.weights[index] = self.weights.get(index, 0.0) + step * value
            for index, value in enumerate(row):
                if value:
                    self.weights[index] = self.weights.get(index, 0.0) - step * value

    def update(self, features: list[float], group: list[list[float]], reward: float, nxt: list[list[float]] | None) -> None:
        current = _dot(self.weights, features)
        nxt_q = 0.0 if not nxt else max(_dot(self.weights, row) for row in nxt)
        difference = reward + self.gamma * nxt_q - current
        for index, value in enumerate(features):
            if value:
                self.weights[index] = self.weights.get(index, 0.0) + self.alpha * difference * value / FEATURE_SCALE


def _answer(game: Position, actions: list[Action]) -> Action:
    hand = [t.uid for t in game.players[game.player].hand]
    best = next(a for a in actions if a.action_type == ActionType.PASS)
    distance = calculate_shanten(hand)
    for action in actions:
        if action.action_type not in (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN):
            continue
        after = calculate_shanten([t for t in hand if t not in action.consume_tiles])
        if after < distance or (after == distance and action.action_type == ActionType.DAIMINKAN):
            best, distance = action, after
    return best


def _kan_action(game: Position, actions: list[Action]) -> Action | None:
    who = game.players[game.player]
    if who.riichi:
        return None
    hand = [t.uid for t in who.hand]
    base = calculate_shanten(hand)
    for action in actions:
        if action.action_type == ActionType.ANKAN:
            removed = action.consume_tiles
        elif action.action_type == ActionType.KAKAN:
            removed = [action.tile]
        else:
            continue
        if calculate_shanten([t for t in hand if t not in removed]) <= base:
            return action
    return None


FEATURE_SCALE = 10.0


def _dot(weights: dict[int, float], features: list[float]) -> float:
    total = 0.0
    for index, value in enumerate(features):
        if value:
            total += weights.get(index, 0.0) * value / FEATURE_SCALE
    return total
