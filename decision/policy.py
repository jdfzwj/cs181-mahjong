"""弃牌策略接口，以及共用的和牌、鸣牌、杠和流局动作。"""

from __future__ import annotations

from abc import ABC, abstractmethod

from riichienv import Action, ActionType, calculate_shanten

from simulator import Choice, Discard, Position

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
