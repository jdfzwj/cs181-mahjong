"""给每一张候选牌补上接受枚数、现物和摸切。

测试的 4 副和之前留出的是同一批。
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from .shanten import improving_tiles, shanten
from .tenhou import RED, read_match
from .train_logs import _log

BASE = 3 * 71 + 154 + 34 + 34 + 3
EXTRA = 10
FEAT = BASE + EXTRA
SHANTEN = BASE - 1
UKEIRE = BASE
GENBUTSU = BASE + 1
TSUMO = BASE + 2


def _marks(table, kind: int) -> tuple[float, float, float]:
    genbutsu = 0.0
    suji = 0.0
    riichi = 0.0
    for seat in table.seats:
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
    return candidate_rows(decision.view, decision.table, decision.view.visible, decision.view.draw), actions.index(decision.shown)


def candidate_rows(view, table, seen, drawn) -> np.ndarray:
    """训练牌谱和在线决策使用同一组候选特征。"""
    context = table.context
    remaining = [4 - int(n) for n in seen]
    dora = context[34:68]
    seats = [value for seat in table.seats for value in seat]
    rows = []
    for action in view.actions:
        cand = view.candidate(action)
        counts = [int(value) for value in cand.hand]
        kind = cand.kind
        dist = float(shanten(counts))
        accept = sum(improving_tiles(counts, remaining)) / 10.0
        genbutsu, suji, riichi = _marks(table, kind)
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
    return np.asarray(rows, dtype=np.float32)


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
