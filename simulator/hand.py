"""和牌形、面子拆分、听牌。

标准形是四面子加一对。七对子、国士无双另外判断。
面子拆分会穷尽每一种将，再把剩下的牌拆成刻子或顺子。
"""

from __future__ import annotations

from functools import lru_cache

from .tiles import TERMINALS_HONORS, counts_of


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


def kokushi_thirteen_wait(counts_without_win) -> bool:
    counts = _as_tuple(counts_without_win)
    return all(counts[i] == 1 for i in TERMINALS_HONORS) and sum(counts) == 13


def is_agari_shape(counts, n_melds: int) -> bool:
    counts = _as_tuple(counts)
    if n_melds == 4 and (is_chiitoitsu(counts) or is_kokushi(counts)):
        return True
    return bool(decompositions(counts, n_melds))


def waits(concealed: list, n_melds: int) -> set[int]:
    """形式听牌的待牌。不管外面还剩没有，空听也算听。"""
    base = counts_of(concealed)
    if sum(base) != 3 * n_melds + 1:
        return set()
    ready = set()
    for kind in range(34):
        if base[kind] >= 4:
            continue
        base[kind] += 1
        if is_agari_shape(tuple(base), n_melds):
            ready.add(kind)
        base[kind] -= 1
    return ready


def chuuren_extra(counts) -> int | None:
    """清九莲的形态。返回多出来的那一张；纯正九莲由和牌张决定，不在这里区分。"""
    counts = _as_tuple(counts)
    if sum(counts) != 14:
        return None
    for suit in range(3):
        base = suit * 9
        if any(counts[i] for i in range(34) if i < base or i >= base + 9):
            continue
        extra = None
        ok = True
        for rank in range(9):
            need = 3 if rank in (0, 8) else 1
            have = counts[base + rank]
            if have == need + 1 and extra is None:
                extra = base + rank
            elif have != need:
                ok = False
                break
        if ok and extra is not None:
            return extra
    return None
