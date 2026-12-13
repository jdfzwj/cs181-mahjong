"""一手牌拆开之后还在的搭法，以及一张牌对某一家分别是什么。

标准形把向听数相同的拆牌都留下：面子、雀头、两面、边张、坎张、对子、孤张。
七对子和国士无双各自成一种拆法，不先并进标准形。
现物、筋、壁、两面还能不能听这张，分开记。不合成一个危险分。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from simulator.tiles import TERMINALS_HONORS


@dataclass(frozen=True, slots=True)
class Reading:
    form: str
    distance: int
    blocks: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class SeatRisk:
    seat: int
    riichi: bool
    noten: float
    ryanmen: float
    other: float
    genbutsu: bool
    suji: bool
    wall: bool
    ryanmen_wait: bool


def readings(counts: list[int], n_melds: int) -> tuple[Reading, ...]:
    key = tuple(counts)
    distance = _standard(key, n_melds)
    if distance < 0:
        parses = ((("complete", 0),),)
    else:
        parses = _standard_parses(key, n_melds, distance)
    found = [Reading("standard", distance, blocks) for blocks in parses]
    if n_melds == 4 and sum(key) >= 13:
        found.append(Reading("chiitoi", _chiitoitsu(key), _pair_blocks(key)))
        found.append(Reading("kokushi", _kokushi(key), _kokushi_blocks(key)))
    return tuple(found)


def form_accepts(counts: list[int], n_melds: int, form: str, remaining: list[int]) -> tuple[int, ...]:
    base = _form_distance(counts, n_melds, form)
    accepted = []
    for kind, copies in enumerate(remaining):
        if copies <= 0 or counts[kind] >= 4:
            continue
        counts[kind] += 1
        if _form_distance(counts, n_melds, form) < base:
            accepted.append(kind)
        counts[kind] -= 1
    return tuple(accepted)


def classify(
    seat: int,
    kind: int,
    furiten: set[int],
    remaining: list[int],
    noten: float,
    ryanmen: float,
    other: float,
    riichi: bool,
) -> SeatRisk:
    mates = _mates(kind)
    patterns = _patterns(kind, furiten, remaining)
    return SeatRisk(
        seat,
        riichi,
        noten,
        ryanmen,
        other,
        kind in furiten,
        bool(mates) and kind not in furiten and all(mate in furiten for mate in mates),
        bool(patterns) and all(patterns),
        any(not walled for walled in patterns),
    )


def _form_distance(counts: list[int], n_melds: int, form: str) -> int:
    key = tuple(counts)
    if form == "chiitoi":
        return _chiitoitsu(key)
    if form == "kokushi":
        return _kokushi(key)
    return _standard(key, n_melds)


def _mates(kind: int) -> list[int]:
    if kind >= 27:
        return []
    suit = kind // 9
    mates = []
    for low in range(6):
        left = suit * 9 + low
        right = left + 3
        if kind == left:
            mates.append(right)
        elif kind == right:
            mates.append(left)
    return mates


def _patterns(kind: int, furiten: set[int], remaining: list[int]) -> list[bool]:
    if kind >= 27:
        return []
    suit = kind // 9
    walled = []
    for low in range(6):
        left = suit * 9 + low
        right = left + 3
        if kind != left and kind != right:
            continue
        mate = right if kind == left else left
        if mate in furiten or remaining[mate] <= 0:
            continue
        walled.append(remaining[left + 1] <= 0 or remaining[left + 2] <= 0)
    return walled


def _pair_blocks(counts: tuple[int, ...]) -> tuple[tuple[str, int], ...]:
    blocks = []
    for kind, copies in enumerate(counts):
        left = copies
        if left >= 2:
            blocks.append(("pair", kind))
            left -= 2
        blocks.extend(("isolated", kind) for _ in range(left))
    return tuple(blocks)


def _kokushi_blocks(counts: tuple[int, ...]) -> tuple[tuple[str, int], ...]:
    terminals = set(TERMINALS_HONORS)
    blocks = []
    for kind, copies in enumerate(counts):
        if copies <= 0:
            continue
        if kind in terminals:
            blocks.append(("yaochu", kind))
            if copies >= 2:
                blocks.append(("head", kind))
            blocks.extend(("isolated", kind) for _ in range(copies - 2 if copies >= 2 else 0))
        else:
            blocks.extend(("isolated", kind) for _ in range(copies))
    return tuple(blocks)


@lru_cache(maxsize=100000)
def _standard_parses(key: tuple[int, ...], n_melds: int, best: int) -> tuple[tuple[tuple[str, int], ...], ...]:
    tiles = list(key)
    tiles_left = sum(tiles)
    found: set[tuple[tuple[str, int], ...]] = set()

    def value(melds: int, partial: int, head: bool) -> int:
        if melds + partial > n_melds:
            partial = n_melds - melds
        return 2 * n_melds - 2 * melds - partial - (1 if head else 0)

    def snapshot(head_kind: int | None, melds_b: list, parts_b: list, isolated: list) -> None:
        blocks = []
        if head_kind is not None:
            blocks.append(("head", head_kind))
        blocks.extend(melds_b)
        blocks.extend(parts_b)
        blocks.extend(isolated)
        for kind, copies in enumerate(tiles):
            blocks.extend(("isolated", kind) for _ in range(copies))
        found.add(tuple(sorted(blocks)))

    def rec(melds: int, partial: int, head_kind: int | None, index: int, melds_b: list, parts_b: list, isolated: list) -> None:
        nonlocal tiles_left
        while index < 34 and tiles[index] == 0:
            index += 1
        current = value(melds, partial, head_kind is not None)
        if current == best:
            snapshot(head_kind, melds_b, parts_b, isolated)
            return
        if index == 34 or melds >= n_melds:
            return
        slots = n_melds - melds
        can_melds = min(slots, tiles_left // 3)
        tiles_after = tiles_left - 3 * can_melds
        can_partial = 1 if slots - can_melds > 0 and tiles_after >= 2 else 0
        if current - 2 * can_melds - can_partial > best:
            return
        if tiles[index] >= 3:
            tiles[index] -= 3
            tiles_left -= 3
            melds_b.append(("koutsu", index))
            rec(melds + 1, partial, head_kind, index, melds_b, parts_b, isolated)
            melds_b.pop()
            tiles[index] += 3
            tiles_left += 3
        if tiles[index] >= 2 and melds + partial < n_melds:
            tiles[index] -= 2
            tiles_left -= 2
            parts_b.append(("pair", index))
            rec(melds, partial + 1, head_kind, index, melds_b, parts_b, isolated)
            parts_b.pop()
            tiles[index] += 2
            tiles_left += 2
        if index < 27 and index % 9 <= 6 and tiles[index + 1] and tiles[index + 2]:
            tiles[index] -= 1
            tiles[index + 1] -= 1
            tiles[index + 2] -= 1
            tiles_left -= 3
            melds_b.append(("shuntsu", index))
            rec(melds + 1, partial, head_kind, index, melds_b, parts_b, isolated)
            melds_b.pop()
            tiles[index] += 1
            tiles[index + 1] += 1
            tiles[index + 2] += 1
            tiles_left += 3
        if index < 27 and index % 9 <= 7 and tiles[index + 1] and melds + partial < n_melds:
            tiles[index] -= 1
            tiles[index + 1] -= 1
            tiles_left -= 2
            label = "penchan" if index % 9 == 0 or index % 9 == 7 else "ryanmen"
            parts_b.append((label, index))
            rec(melds, partial + 1, head_kind, index, melds_b, parts_b, isolated)
            parts_b.pop()
            tiles[index] += 1
            tiles[index + 1] += 1
            tiles_left += 2
        if index < 27 and index % 9 <= 6 and tiles[index + 2] and melds + partial < n_melds:
            tiles[index] -= 1
            tiles[index + 2] -= 1
            tiles_left -= 2
            parts_b.append(("kanchan", index))
            rec(melds, partial + 1, head_kind, index, melds_b, parts_b, isolated)
            parts_b.pop()
            tiles[index] += 1
            tiles[index + 2] += 1
            tiles_left += 2
        saved = tiles[index]
        tiles[index] = 0
        tiles_left -= saved
        isolated.extend(("isolated", index) for _ in range(saved))
        rec(melds, partial, head_kind, index + 1, melds_b, parts_b, isolated)
        del isolated[-saved:]
        tiles[index] = saved
        tiles_left += saved

    for kind in range(34):
        if tiles[kind] >= 2:
            tiles[kind] -= 2
            tiles_left -= 2
            rec(0, 0, kind, 0, [], [], [])
            tiles[kind] += 2
            tiles_left += 2
    rec(0, 0, None, 0, [], [], [])
    if not found:
        raise RuntimeError("标准形没有拆出来")
    return tuple(sorted(found))


# 读牌实验分别计算三种牌型的距离，保留次优牌型的拆解。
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
