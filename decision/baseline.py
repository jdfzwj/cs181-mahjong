"""完整动作策略和只需实现弃牌选择的策略基类。"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

from riichienv import Action, ActionType, calculate_shanten

from riichi.scoring import ron_yaku
from simulator import Choice, Discard, Position

from .risk import RiskModel
from .state import TurnView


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
        return self.choose(TurnView.from_position(game))


class RandomPolicy:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def react(self, game: Position) -> Choice:
        return self.rng.choice(game.actions)


class Greedy(DiscardPolicy):
    """优先降低向听，再最大化有效进张。牌效相同时沿用原有风险判定。"""

    def choose(self, view: TurnView) -> Discard:
        plain = [a for a in view.actions if not a.riichi]
        distance = min(view.describe(a).distance for a in plain)
        candidates = [a for a in plain if view.describe(a).distance == distance]
        best_count = max(view.describe(a).ukeire for a in candidates)
        tied = [a for a in candidates if view.describe(a).ukeire == best_count]
        if len(tied) == 1:
            best = tied[0]
        else:
            risk = RiskModel(view.game)
            best = min(tied, key=lambda a: (risk.estimate(view.kind(a)).loss, view.kind(a), a.uid))
        riichi = Discard(best.uid, riichi=True)
        if riichi in view.actions and not ron_yaku(view.game, view.describe(best).hand, False):
            return riichi
        return best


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
