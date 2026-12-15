"""根据可见牌计算各类未见牌和有效进张。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .shanten import shanten
from .tiles import Tile, counts_of

if TYPE_CHECKING:
    from simulator import Position


def remaining_counts(game: Position, hand: list[Tile] | None = None, discarded: int | None = None) -> list[int]:
    """模拟弃牌时传入打出后的手牌和刚打出的牌种，河中尚无这张牌。"""
    remaining = [4 - n for n in game.visible_counts(hand)]
    if discarded is not None:
        remaining[discarded] = max(0, remaining[discarded] - 1)
    return remaining


def improving_tiles(counts: list[int], remaining: list[int]) -> list[int]:
    base = shanten(counts)
    mask = [0] * 34
    trial = counts.copy()
    for kind, copies in enumerate(remaining):
        if copies > 0 and counts[kind] < 4:
            trial[kind] += 1
            if shanten(trial) < base:
                mask[kind] = copies
            trial[kind] -= 1
    return mask


def ukeire(game: Position, hand: list[Tile], discarded: int) -> tuple[int, list[int]]:
    mask = improving_tiles(counts_of(hand), remaining_counts(game, hand, discarded))
    return sum(mask), mask
