"""给每一张候选牌补上接受枚数、现物和摸切。

测试的 4 副和之前留出的是同一批。
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from .fast_shanten import distance, ukeire
from .tenhou import RED, read_match
from .train_logs import _log

BASE = 3 * 71 + 154 + 34 + 34 + 3
EXTRA = 10
FEAT = BASE + EXTRA
SHANTEN = BASE - 1
UKEIRE = BASE
GENBUTSU = BASE + 1
TSUMO = BASE + 2


def _slots(decision) -> int:
    opened = int(round(sum(decision.table.context[119:153]) / 3.0))
    return max(1, 4 - min(4, opened))


def _marks(decision, kind: int) -> tuple[float, float, float]:
    genbutsu = 0.0
    suji = 0.0
    riichi = 0.0
    for seat in decision.table.seats:
        if seat[68] <= 0:
            continue
        riichi += 1.0
        river = seat[:34]
        if river[kind] > 0:
            genbutsu = 1.0
        if kind >= 27:
            continue
        number = kind % 9
        suit = kind // 9
        for delta in (-3, 3):
            other = number + delta
            if 0 <= other <= 8 and river[suit * 9 + other] > 0:
                suji = 1.0
    return genbutsu, suji, riichi


def _rows(decision) -> tuple[np.ndarray, int] | None:
    actions = decision.view.actions
    if decision.shown not in actions or len(actions) < 2:
        return None
    context = decision.table.context
    slots = _slots(decision)
    seen = decision.view.visible
    dora = context[34:68]
    drawn = decision.view.draw
    seats = [value for seat in decision.table.seats for value in seat]
    rows = []
    label = 0
    for index, action in enumerate(actions):
        cand = decision.view.candidate(action)
        counts = [int(value) for value in cand.hand]
        kind = cand.kind
        dist = float(distance(counts, slots))
        accept = ukeire(counts, slots, seen) / 10.0
        genbutsu, suji, riichi = _marks(decision, kind)
        tsumo = 0.0
        if drawn is not None and kind == drawn // 4 and (cand.aka > 0) == (drawn in RED):
            tsumo = 1.0
        kept = sum(float(cand.hand[tile]) * dora[tile] for tile in range(34))
        honor = 1.0 if kind >= 27 else 0.0
        terminal = 1.0 if honor or kind % 9 in (0, 8) else 0.0
        one = [0.0] * 34
        one[kind] = 1.0
        rows.append(
            seats
            + list(context)
            + list(cand.hand)
            + one
            + [cand.aka, cand.declare, dist, accept, genbutsu, tsumo, suji, kept / 3.0, float(dora[kind]), seen[kind] / 4.0, terminal, honor, riichi / 3.0]
        )
        if action == decision.shown:
            label = index
    return np.asarray(rows, dtype=np.float32), label


def pack_log(log_id: str) -> tuple[list[tuple[np.ndarray, int]], int]:
    try:
        decisions, errors = read_match(_log(log_id), labels=False)
    except (OSError, TimeoutError):
        return [], 1
    packed = []
    for decision in decisions:
        row = _rows(decision)
        if row is not None:
            packed.append(row)
    return packed, errors
