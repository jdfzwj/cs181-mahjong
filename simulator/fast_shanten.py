"""查表向听。

表和 Mortal 用的是同一套，和牌是 -1，听牌是 0。
"""

from __future__ import annotations

import gzip
import os
from functools import lru_cache
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

_DATA = Path(__file__).resolve().parents[1] / "teacher" / "Mortal-S42" / "runtime" / "libriichi" / "src" / "algo" / "data"
_SUHAI_LEN = 1_940_777
_JIHAI_LEN = 78_032
_TERMINALS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


def _load(name: str, length: int) -> np.ndarray:
    raw = np.frombuffer(gzip.decompress((_DATA / name).read_bytes()), dtype=np.uint8)
    rows = raw.reshape(length, 5)
    table = np.empty((length, 10), dtype=np.int16)
    table[:, 0::2] = rows & 0x0F
    table[:, 1::2] = rows >> 4
    return table


SUHAI = _load("shanten_suhai.bin.gz", _SUHAI_LEN)
JIHAI = _load("shanten_jihai.bin.gz", _JIHAI_LEN)
_ZERO = np.zeros(10, dtype=np.int16)


def _row(table: np.ndarray, index: int) -> np.ndarray:
    if 0 <= index < len(table):
        return table[index]
    return _ZERO


def _add_suhai(lhs: np.ndarray, index: int, slots: int) -> None:
    tab = _row(SUHAI, index)
    for col in range(5 + slots, 4, -1):
        best = min(int(lhs[col]) + int(tab[0]), int(lhs[0]) + int(tab[col]))
        for part in range(5, col):
            best = min(best, int(lhs[part]) + int(tab[col - part]), int(lhs[col - part]) + int(tab[part]))
        lhs[col] = best
    for col in range(slots, -1, -1):
        best = int(lhs[col]) + int(tab[0])
        for part in range(col):
            best = min(best, int(lhs[part]) + int(tab[col - part]))
        lhs[col] = best


def _add_jihai(lhs: np.ndarray, index: int, slots: int) -> None:
    tab = _row(JIHAI, index)
    col = slots + 5
    best = min(int(lhs[col]) + int(tab[0]), int(lhs[0]) + int(tab[col]))
    for part in range(5, col):
        best = min(best, int(lhs[part]) + int(tab[col - part]), int(lhs[col - part]) + int(tab[part]))
    lhs[col] = best


def _base5(counts, start: int, end: int) -> int:
    acc = 0
    for index in range(start, end):
        acc = acc * 5 + int(counts[index])
    return acc


def _normal(counts, slots: int) -> int:
    acc = _row(SUHAI, _base5(counts, 0, 9)).astype(np.int16, copy=True)
    _add_suhai(acc, _base5(counts, 9, 18), slots)
    _add_suhai(acc, _base5(counts, 18, 27), slots)
    _add_jihai(acc, _base5(counts, 27, 34), slots)
    return int(acc[5 + slots]) - 1


def _chiitoitsu(counts) -> int:
    pairs = 0
    kinds = 0
    for value in counts:
        if value <= 0:
            continue
        kinds += 1
        if value >= 2:
            pairs += 1
    return 6 - pairs + max(0, 7 - kinds)


def _kokushi(counts) -> int:
    kinds = 0
    pair = 0
    for index in _TERMINALS:
        if counts[index] <= 0:
            continue
        kinds += 1
        if counts[index] >= 2:
            pair = 1
    return 13 - kinds - pair


@lru_cache(maxsize=400000)
def _cached(key: tuple[int, ...], slots: int) -> int:
    best = _normal(key, slots)
    if slots == 4 and sum(key) >= 13 and best > 0:
        best = min(best, _chiitoitsu(key), _kokushi(key))
    return best


def distance(counts, slots: int) -> int:
    return _cached(tuple(int(value) for value in counts), slots)


def ukeire(counts, slots: int, seen) -> int:
    base = distance(counts, slots)
    total = 0
    for kind in range(34):
        if counts[kind] >= 4:
            continue
        copies = 4 - int(seen[kind])
        if copies <= 0:
            continue
        counts[kind] += 1
        if distance(counts, slots) < base:
            total += copies
        counts[kind] -= 1
    return total
