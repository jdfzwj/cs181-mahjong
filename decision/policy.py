"""策略接口，以及共用的合法动作处理。"""

from __future__ import annotations

from abc import ABC, abstractmethod

from riichienv import Action, ActionType, calculate_shanten

from simulator import Choice, Discard, Position

from .state import TurnView


class DiscardPolicy(ABC):
    """以弃牌评分为核心，同时为基线策略提供完整合法动作接口。"""

    @abstractmethod
    def choose(self, view: TurnView) -> Discard: ...

    def react(self, game: Position) -> Choice:
        native = [a for a in game.actions if isinstance(a, Action)]
        for action in native:
            if action.action_type in (ActionType.RON, ActionType.TSUMO, ActionType.KYUSHU_KYUHAI):
                return action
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
        """选择非弃牌动作。子类可覆盖此方法实现自己的动作模型。"""
        if (kan := _kan_action(game, actions)) is not None:
            return kan
        return _answer(game, actions)


def _answer(game: Position, actions: list[Action]) -> Action | None:
    hand = [t.uid for t in game.players[game.player].hand]
    best = next((a for a in actions if a.action_type == ActionType.PASS), None)
    if best is None:
        return None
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
