"""计算打出一张牌后，还有哪些牌能降低向听数、各有多少枚未见。

ukeire 接收弃牌后的手牌和刚打出的牌种，返回有效进张总枚数及按 34 种牌的明细。
未见牌包括对手暗手和王牌中的牌，因此进张枚数只表示本家视角下的估计。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .shanten import shanten_with_melds
from .tiles import Tile, counts_of

if TYPE_CHECKING:
    from simulator import Position


def remaining_counts(game: Position, hand: list[Tile] | None = None, discarded: int | None = None) -> list[int]:
    """模拟弃牌时传入打出后的手牌和刚打出的牌种，河中尚无这张牌。"""
    remaining = [4 - n for n in game.visible_counts(hand)]
    if discarded is not None:
        remaining[discarded] = max(0, remaining[discarded] - 1)
    return remaining


def improving_tiles(counts: list[int], remaining: list[int], fixed_melds: int = 0) -> list[int]:
    base = shanten_with_melds(counts, fixed_melds)
    mask = [0] * 34
    trial = counts.copy()
    for kind, copies in enumerate(remaining):
        if copies > 0 and counts[kind] < 4:
            trial[kind] += 1
            if shanten_with_melds(trial, fixed_melds) < base:
                mask[kind] = copies
            trial[kind] -= 1
    return mask


def ukeire(game: Position, hand: list[Tile], discarded: int) -> tuple[int, list[int]]:
    mask = improving_tiles(counts_of(hand), remaining_counts(game, hand, discarded),
                           len(game.players[game.player].melds))
    return sum(mask), mask
