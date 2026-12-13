"""实战和牌谱共用的公开牌桌与候选弃牌编码。"""

from __future__ import annotations

from dataclasses import dataclass

from simulator import Position
from simulator.tiles import next_dora

SHAPES = ("ryanmen", "kanchan", "penchan", "shanpon", "tanki")


@dataclass(frozen=True)
class TableView:
    seats: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]
    context: tuple[float, ...]


@dataclass(frozen=True)
class DiscardView:
    table: TableView
    hand: tuple[float, ...]
    kind: int
    aka: float
    declare: float
    uid: int


def public_table(game: Position, player: int) -> TableView:
    seats = tuple(_seat_row(game, (player + offset) % 4) for offset in (1, 2, 3))
    return TableView(seats, tuple(_context_row(game, player)))


def _seat_row(game: Position, seat: int) -> tuple[float, ...]:
    who = game.players[seat]
    river = _count(item.tile.kind for item in who.river)
    melds = _count(tile.kind for meld in who.melds for tile in meld.tiles)
    flags = (1.0 if who.riichi else 0.0, float(len(who.melds)), float(len(who.river)))
    return tuple(river + melds + list(flags))


def _context_row(game: Position, player: int) -> list[float]:
    indicators = [0.0] * 34
    dora = [0.0] * 34
    for marker in game.indicators:
        indicators[marker.kind] += 1.0
        dora[next_dora(marker.kind)] += 1.0
    who = game.players[player]
    scores = [game.scores[(player + offset) % 4] / 25000.0 for offset in range(4)]
    seat = [0.0] * 4
    seat[(player - game.dealer) % 4] = 1.0
    wind = [0.0] * 4
    wind[min(game.kyoku // 4, 3)] = 1.0
    own_river = _count(item.tile.kind for item in who.river)
    own_melds = _count(tile.kind for meld in who.melds for tile in meld.tiles)
    return (
        indicators
        + dora
        + scores
        + [float(game.kyoku), float(game.honba), float(game.sticks), float(game.live_count)]
        + [1.0 if player == game.dealer else 0.0]
        + seat
        + wind
        + own_river
        + own_melds
        + [1.0 if who.riichi else 0.0]
    )


def _count(kinds) -> list[float]:
    row = [0.0] * 34
    for kind in kinds:
        row[kind] += 1.0
    return row
