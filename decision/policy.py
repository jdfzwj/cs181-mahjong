"""策略接口，以及共用的合法动作处理。"""

from __future__ import annotations

from abc import ABC, abstractmethod

from riichienv import Action, ActionType

from simulator import Choice, Discard, Position
from simulator.rules.shanten import shanten_with_melds

from .actions import native_action_score
from .state import TurnView


class DiscardPolicy(ABC):
    """以弃牌评分为核心，同时为基线策略提供完整合法动作接口。"""

    @abstractmethod
    def choose(self, view: TurnView) -> Discard: ...

    def react(self, game: Position) -> Choice:
        native = [a for a in game.actions if isinstance(a, Action)]
        combined = self.choose_all(game, native, game.discards)
        if combined is not None:
            return combined
        if native:
            choice = self.choose_native(game, native)
            if choice is not None:
                return choice
        if not game.discards:
            raise ValueError("当前策略没有可选择的合法动作")
        return self.choose(TurnView.from_position(game))

    def choose_all(self, game: Position, native: list[Action],
                   discards: list[Discard]) -> Choice | None:
        """可选的全动作入口。默认策略保留原有动作优先级。"""
        return None

    def choose_native(self, game: Position, actions: list[Action]) -> Action | None:
        """为未覆盖完整动作入口的弃牌策略提供独立原生动作启发式。"""
        wins = [action for action in actions
                if action.action_type in (ActionType.RON, ActionType.TSUMO)]
        if wins:
            return max(wins, key=lambda action: native_action_score(game, action))
        if (kan := _kan_action(game, actions)) is not None:
            return kan
        return _answer(game, actions)


def _answer(game: Position, actions: list[Action]) -> Action | None:
    hero = game.players[game.player]
    hand = [t.uid for t in hero.hand]
    best = next((a for a in actions if a.action_type == ActionType.PASS), None)
    if best is None:
        return None
    distance = shanten_with_melds(hand, len(hero.melds))
    for action in actions:
        if action.action_type not in (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN):
            continue
        after = [t for t in hand if t not in action.consume_tiles]
        after_distance = shanten_with_melds(after, len(hero.melds) + 1)
        if after_distance < distance or (after_distance == distance and action.action_type == ActionType.DAIMINKAN):
            best, distance = action, after_distance
    return best


def _kan_action(game: Position, actions: list[Action]) -> Action | None:
    who = game.players[game.player]
    if who.riichi:
        return None
    hand = [t.uid for t in who.hand]
    base = shanten_with_melds(hand, len(who.melds))
    for action in actions:
        if action.action_type == ActionType.ANKAN:
            removed = {*action.consume_tiles}
            if action.tile is not None:
                removed.add(action.tile)
            fixed = len(who.melds) + 1
        elif action.action_type == ActionType.KAKAN:
            removed = {action.tile}
            fixed = len(who.melds)
        else:
            continue
        after = [t for t in hand if t not in removed]
        if shanten_with_melds(after, fixed) <= base:
            return action
    return None
