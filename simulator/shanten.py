"""向听。

返回值：和牌形是 -1，听牌是 0，再往上是还要进几张才听牌。
门清时取标准形、七对子、国士无双里最小的那个。
"""

from __future__ import annotations

from functools import lru_cache

from .tiles import TERMINALS_HONORS


def shanten(counts, n_melds: int = 4) -> int:
    key = tuple(counts)
    best = _standard(key, n_melds)
    if n_melds == 4 and sum(key) >= 13 and all(n <= 4 for n in key):
        best = min(best, _chiitoitsu(key), _kokushi(key))
    return best


def _chiitoitsu(counts: tuple[int, ...]) -> int:
    pairs = sum(1 for n in counts if n >= 2)
    kinds = sum(1 for n in counts if n >= 1)
    return 6 - pairs + max(0, 7 - kinds)


def _kokushi(counts: tuple[int, ...]) -> int:
    kinds = sum(1 for i in TERMINALS_HONORS if counts[i] > 0)
    pair = any(counts[i] >= 2 for i in TERMINALS_HONORS)
    return 13 - kinds - (1 if pair else 0)


@lru_cache(maxsize=300000)
def _standard(key: tuple[int, ...], n_melds: int) -> int:
    tiles = list(key)
    best = 2 * n_melds

    def consider(melds: int, partial: int, head: bool) -> None:
        nonlocal best
        if melds > n_melds:
            return
        if melds + partial > n_melds:
            partial = n_melds - melds
        value = 2 * n_melds - 2 * melds - partial - (1 if head else 0)
        if value < best:
            best = value

    def rec(melds: int, partial: int, head: bool, index: int) -> None:
        nonlocal best
        if best <= -1:
            return
        while index < 34 and tiles[index] == 0:
            index += 1
        consider(melds, partial, head)
        if index == 34 or melds >= n_melds:
            return
        slots = n_melds - melds
        left = sum(tiles[index:])
        make = min(slots, left // 3)
        extra = 0
        if partial == 0 and make < slots and left - 3 * make >= 2:
            extra = 1
        floor = 2 * slots - partial - (1 if head else 0) - 2 * make - extra
        if floor >= best:
            return
        if tiles[index] >= 3:
            tiles[index] -= 3
            rec(melds + 1, partial, head, index)
            tiles[index] += 3
        if tiles[index] >= 2 and melds + partial < n_melds:
            tiles[index] -= 2
            rec(melds, partial + 1, head, index)
            tiles[index] += 2
        if index < 27 and index % 9 <= 6 and tiles[index + 1] and tiles[index + 2]:
            tiles[index] -= 1
            tiles[index + 1] -= 1
            tiles[index + 2] -= 1
            rec(melds + 1, partial, head, index)
            tiles[index] += 1
            tiles[index + 1] += 1
            tiles[index + 2] += 1
        if index < 27 and index % 9 <= 7 and tiles[index + 1] and melds + partial < n_melds:
            tiles[index] -= 1
            tiles[index + 1] -= 1
            rec(melds, partial + 1, head, index)
            tiles[index] += 1
            tiles[index + 1] += 1
        if index < 27 and index % 9 <= 6 and tiles[index + 2] and melds + partial < n_melds:
            tiles[index] -= 1
            tiles[index + 2] -= 1
            rec(melds, partial + 1, head, index)
            tiles[index] += 1
            tiles[index + 2] += 1
        saved = tiles[index]
        tiles[index] = 0
        rec(melds, partial, head, index + 1)
        tiles[index] = saved

    for kind in range(34):
        if tiles[kind] >= 2:
            tiles[kind] -= 2
            rec(0, 0, True, 0)
            tiles[kind] += 2
    rec(0, 0, False, 0)
    return best
