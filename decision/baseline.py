"""定义弃牌实验共用的行动规则，并提供三种对照策略。

DiscardPolicy.react 统一处理和牌、九种九牌、吃碰杠和跳过。
子类的 choose 决定打哪张牌、是否立直。Greedy 依次比较向听数、进张枚数和放铳损失。
DiscardPrior 对向听、进张、现物和摸入牌加权打分。RandomPolicy 从全部合法动作中随机选择。
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

from riichienv import Action, ActionType, calculate_shanten

from riichi.scoring import ron_yaku
from riichi.tiles import Tile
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


class DiscardPrior(DiscardPolicy):
    """队友的四项冻结先验。现物按至少一家立直家的牌河判定。"""

    def rank(self, view: TurnView) -> list[Discard]:
        safe = {
            item.tile.kind
            for seat, who in enumerate(view.game.players) if seat != view.player and who.riichi
            for item in who.river
        }
        draw = Tile(view.game.draw) if view.game.draw is not None else None

        def score(action: Discard) -> float:
            candidate = view.describe(action)
            tile = candidate.tile
            drawn = draw is not None and (tile.kind, tile.aka) == (draw.kind, draw.aka)
            return (
                -9 * candidate.distance + 0.15 * (candidate.ukeire / 10)
                + 4 * (tile.kind in safe) + 2 * drawn
            )

        # 同分时优先普通弃牌，再按牌号排序，避免依赖牌谱的动作顺序。
        return sorted(view.actions, key=lambda a: (-score(a), a.riichi, a.uid))

    def choose(self, view: TurnView) -> Discard:
        return self.rank(view)[0]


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
