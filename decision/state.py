"""将实战和回放中的 Position 整理成同一套弃牌候选，供策略和评估共用。

TurnView 按牌种、是否赤牌、是否立直合并重复动作。
post_riichi_choice 判断这次选择是否纳入立直后实验。
describe(action) 返回 Candidate，其中保存弃牌后的手牌，向听数和有效进张按需计算。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from simulator.rules.tiles import Tile
from simulator.rules.ukeire import ukeire
from simulator.rules.shanten import shanten_with_melds
from simulator import Discard, Position


@dataclass
class Candidate:
    """打出 tile 后的手牌。普通弃牌与打出同一张牌立直共享牌效。"""

    game: Position
    tile: Tile
    hand: list[Tile]

    @cached_property
    def distance(self) -> int:
        melds = len(self.game.players[self.game.player].melds)
        return shanten_with_melds(self.hand, melds)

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
    def __init__(self, game: Position, player: int, actions: list[Discard], *,
                 collapse_equivalent: bool = True):
        if player != game.player:
            raise ValueError("观测与行动者不匹配")
        self.game = game
        self.player = player
        self._tiles = {t.uid: t for t in game.players[player].hand}
        # 实战保留实体编号，MJAI 只区分牌种、赤牌与立直。两边都按后者计候选。
        if collapse_equivalent:
            distinct = {}
            for action in actions:
                tile = self._tiles[action.uid]
                distinct.setdefault((tile.kind, tile.aka, action.riichi), action)
            actions = list(distinct.values())
        self.actions = actions
        self._candidates: dict[int, Candidate] = {}

    @classmethod
    def from_position(cls, game: Position, *, collapse_equivalent: bool = True) -> TurnView:
        return cls(game, game.player, game.discards, collapse_equivalent=collapse_equivalent)

    @property
    def facing_riichi(self) -> bool:
        return any(who.riichi for seat, who in enumerate(self.game.players) if seat != self.player)

    @property
    def post_riichi_choice(self) -> bool:
        return len(self.actions) > 1 and not self.game.players[self.player].riichi and self.facing_riichi

    def kind(self, action: Discard) -> int:
        return self._tiles[action.uid].kind

    def describe(self, action: Discard) -> Candidate:
        if action.uid not in self._candidates:
            # 回放中同种普通牌可能共用 uid，只移除一枚。
            hand = self.game.players[self.player].hand.copy()
            tile = self._tiles[action.uid]
            hand.remove(tile)
            self._candidates[action.uid] = Candidate(self.game, tile, hand)
        return self._candidates[action.uid]
