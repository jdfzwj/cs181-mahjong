"""枚举和牌后的手牌拆法，供 replay.labels 判断和牌前的听牌形。

decompositions 从牌种计数中选出将牌，再递归拆出指定数量的顺子或刻子。
保留所有可行拆法，因为同一张和牌可能既能组成顺子，也能组成对子。
七对子和国士无双由单独的函数判断。
"""

from __future__ import annotations

from functools import lru_cache

from riichi.tiles import TERMINALS_HONORS


def _as_tuple(counts) -> tuple[int, ...]:
    if isinstance(counts, tuple):
        return counts
    return tuple(counts)


@lru_cache(maxsize=200000)
def _melds(counts: tuple[int, ...], need: int) -> tuple[tuple[tuple, ...], ...]:
    if need == 0:
        return ((),) if sum(counts) == 0 else ()
    i = 0
    while i < 34 and counts[i] == 0:
        i += 1
    if i == 34:
        return ()
    found = []
    bag = list(counts)
    if bag[i] >= 3:
        bag[i] -= 3
        for rest in _melds(tuple(bag), need - 1):
            found.append((("p", i),) + rest)
        bag[i] += 3
    if i < 27 and i % 9 <= 6 and bag[i + 1] and bag[i + 2]:
        bag[i] -= 1
        bag[i + 1] -= 1
        bag[i + 2] -= 1
        for rest in _melds(tuple(bag), need - 1):
            found.append((("c", i),) + rest)
        bag[i] += 1
        bag[i + 1] += 1
        bag[i + 2] += 1
    return tuple(found)


@lru_cache(maxsize=100000)
def decompositions(counts: tuple[int, ...], n_melds: int) -> tuple[tuple, ...]:
    """每一种拆法是 (将的牌种, (面子, ...))。面子是 ('p', 牌种) 或 ('c', 顺子起点)。"""
    counts_list = list(counts)
    if sum(counts_list) != 3 * n_melds + 2:
        return ()
    found = []
    for i in range(34):
        if counts_list[i] < 2:
            continue
        counts_list[i] -= 2
        for melds in _melds(tuple(counts_list), n_melds):
            found.append((i, melds))
        counts_list[i] += 2
    return tuple(found)


def is_chiitoitsu(counts) -> bool:
    counts = _as_tuple(counts)
    return sum(counts) == 14 and sum(1 for n in counts if n == 2) == 7 and all(n in (0, 2) for n in counts)


def is_kokushi(counts) -> bool:
    counts = _as_tuple(counts)
    if sum(counts) != 14:
        return False
    for i, n in enumerate(counts):
        if i in TERMINALS_HONORS:
            if n not in (1, 2):
                return False
        elif n:
            return False
    return sum(1 for i in TERMINALS_HONORS if counts[i] == 2) == 1
