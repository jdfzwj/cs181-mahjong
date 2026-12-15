"""仅供离线监督。用对手暗手计算向听、待牌形、待牌种数与最高荣和点数。"""

from __future__ import annotations

from riichienv import Conditions, HandEvaluator, calculate_shanten

from riichi.hand import decompositions, is_chiitoitsu, is_kokushi
from riichi.tiles import Tile, counts_of
from simulator import Position

SHAPES = ("ryanmen", "kanchan", "penchan", "shanpon", "tanki")
POINT_UNIT = 1000.0
EMPTY_TARGET = ((0.0,) * (len(SHAPES) + 3),) * 3


def threat_target(game: Position, hands: list[list[int]], double=()) -> tuple[tuple[float, ...], ...]:
    return tuple(
        _threat(game, seat, hands[seat], seat in double)
        for seat in ((game.player + i) % 4 for i in (1, 2, 3))
    )


def _threat(game: Position, seat: int, hand: list[int], double: bool) -> tuple[float, ...]:
    distance = calculate_shanten(hand)
    zeros = (float(distance),) + (0.0,) * 7
    if distance != 0:
        return zeros
    who = game.players[seat]
    melds = [m.native for m in who.melds]
    tiles = [Tile(t) for t in hand]
    locked = game.visible_counts(tiles)
    alive = [k for k in HandEvaluator(hand, melds).get_waits() if locked[k] < 4]
    counts = counts_of(tiles)
    bits = [0.0] * len(SHAPES)
    best = 0
    for kind in alive:
        for shape in _shapes(counts, 4 - len(melds), kind):
            bits[SHAPES.index(shape)] = 1.0
        win = kind * 4 + 1
        result = HandEvaluator(hand + [win], melds).calc(
            win, [t.uid for t in game.indicators],
            Conditions(player_wind=(seat - game.dealer) % 4, round_wind=game.kyoku // 4,
                       riichi=who.riichi, double_riichi=double),
        )
        if result.is_win:
            best = max(best, result.ron_agari)
    return (0.0, *bits, float(len(alive)), best / POINT_UNIT)


def _shapes(counts: list[int], n_melds: int, kind: int) -> set[str]:
    trial = list(counts)
    trial[kind] += 1
    key = tuple(trial)
    found = set()
    if n_melds == 4 and (is_chiitoitsu(key) or is_kokushi(key)):
        found.add("tanki")
    for pair, melds in decompositions(key, n_melds):
        if pair == kind:
            found.add("tanki")
        for meld in melds:
            if meld[0] == "p" and meld[1] == kind:
                found.add("shanpon")
            if meld[0] != "c" or kind not in (meld[1], meld[1] + 1, meld[1] + 2):
                continue
            offset = kind - meld[1]
            if offset == 1:
                found.add("kanchan")
            elif offset == 0:
                found.add("penchan" if meld[1] % 9 == 6 else "ryanmen")
            else:
                found.add("penchan" if meld[1] % 9 == 0 else "ryanmen")
    return found
