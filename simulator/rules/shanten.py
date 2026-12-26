"""从 34 种牌的枚数计算向听数，供进张枚举和摸牌前瞻反复调用。

shanten(counts) 将计数还原为 RiichiEnv 接受的实体牌编号，按计数缓存结果。
返回 0 表示听牌，-1 表示手牌已构成和牌形。
"""

from functools import lru_cache

from riichienv import calculate_shanten
from .tiles import Tile, counts_of


def shanten(counts) -> int:
    return _distance(tuple(counts))


@lru_cache(maxsize=100000)
def _distance(counts: tuple[int, ...]) -> int:
    return calculate_shanten([4 * k + i for k, n in enumerate(counts) for i in range(n)])


def shanten_with_melds(hand, fixed_melds: int) -> int:
    """计算含固定副露的手牌向听数，``hand`` 只含未鸣牌的手牌。"""
    if not 0 <= fixed_melds <= 4:
        raise ValueError("固定面子数需在 0 到 4 之间")
    count_vector = len(hand) == 34 and all(0 <= int(value) <= 4 for value in hand)
    if count_vector:
        counts = tuple(map(int, hand))
    else:
        tiles = [Tile(tile) for tile in hand] if hand and isinstance(hand[0], int) else hand
        counts = tuple(counts_of(tiles))
    maximum_concealed = 14 - 3 * fixed_melds
    if maximum_concealed - 1 <= sum(counts) <= maximum_concealed:
        return _distance(counts)
    if sum(counts) > maximum_concealed:
        return min(
            shanten_with_melds(_remove(counts, kind), fixed_melds)
            for kind, count in enumerate(counts) if count
        )
    if fixed_melds == 0:
        return _distance(counts)
    return _open_distance(counts, fixed_melds)


@lru_cache(maxsize=100000)
def _open_distance(counts: tuple[int, ...], fixed_melds: int) -> int:
    @lru_cache(maxsize=None)
    def search(remaining: tuple[int, ...], melds: int, taatsu: int, pair: bool) -> int:
        total_melds = fixed_melds + melds
        if total_melds > 4:
            return 8
        first = next((i for i, count in enumerate(remaining) if count), None)
        if first is None:
            useful_taatsu = min(taatsu, 4 - total_melds)
            return 8 - 2 * total_melds - useful_taatsu - int(pair)

        best = search(_remove(remaining, first), melds, taatsu, pair)
        if remaining[first] >= 3:
            best = min(best, search(_remove(remaining, first, 3), melds + 1, taatsu, pair))
        if first < 27 and first % 9 <= 6 and remaining[first + 1] and remaining[first + 2]:
            trial = _remove(_remove(_remove(remaining, first), first + 1), first + 2)
            best = min(best, search(trial, melds + 1, taatsu, pair))
        if remaining[first] >= 2:
            trial = _remove(remaining, first, 2)
            if not pair:
                best = min(best, search(trial, melds, taatsu, True))
            else:
                best = min(best, search(trial, melds, taatsu + 1, pair))
        if first < 27 and first % 9 <= 7 and remaining[first + 1]:
            trial = _remove(_remove(remaining, first), first + 1)
            best = min(best, search(trial, melds, taatsu + 1, pair))
        if first < 27 and first % 9 <= 6 and remaining[first + 2]:
            trial = _remove(_remove(remaining, first), first + 2)
            best = min(best, search(trial, melds, taatsu + 1, pair))
        return best

    return search(counts, 0, 0, False)


def _remove(counts: tuple[int, ...], kind: int, amount: int = 1) -> tuple[int, ...]:
    values = list(counts)
    values[kind] -= amount
    return tuple(values)
