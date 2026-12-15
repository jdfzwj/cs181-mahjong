"""单次弃牌决策的可见状态。牌效按需计算，选择动作由策略负责。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from riichienv import calculate_shanten

from riichi.tiles import Tile
from riichi.ukeire import ukeire
from simulator import Discard, Position


@dataclass
class Candidate:
    """打出 tile 后的手牌。普通弃牌与打出同一张牌立直共享牌效。"""

    game: Position
    tile: Tile
    hand: list[Tile]

    @cached_property
    def distance(self) -> int:
        return calculate_shanten([tile.uid for tile in self.hand])

    @cached_property
    def _improvements(self) -> tuple[int, list[int]]:
        return ukeire(self.game, self.hand, self.tile.kind)

    @property
    def ukeire(self) -> int:
        return self._improvements[0]

    @property
    def accept(self) -> list[int]:
        """按 34 种牌列出能降低向听数的未见枚数。"""
        return self._improvements[1]


class TurnView:
    def __init__(self, game: Position, player: int, actions: list[Discard]):
        if player != game.player:
            raise ValueError("观测与行动者不匹配")
        self.game = game
        self.player = player
        self.actions = actions
        self._tiles = {t.uid: t for t in game.players[player].hand}
        self._candidates: dict[int, Candidate] = {}

    @classmethod
    def from_position(cls, game: Position) -> TurnView:
        return cls(game, game.player, game.discards)

    @property
    def facing_riichi(self) -> bool:
        return any(who.riichi for seat, who in enumerate(self.game.players) if seat != self.player)

    def kind(self, action: Discard) -> int:
        return self._tiles[action.uid].kind

    def describe(self, action: Discard) -> Candidate:
        if action.uid not in self._candidates:
            hand = self.game.players[self.player].hand
            self._candidates[action.uid] = Candidate(
                self.game, self._tiles[action.uid], [t for t in hand if t.uid != action.uid]
            )
        return self._candidates[action.uid]
