"""从各家牌河和立直状态推断听牌概率，供 RiskModel 估计放铳风险。

infer_beliefs 逐张读取弃牌，更新未听、两面听、其他听三种状态的概率。
已立直的玩家视为必然听牌。rate_tables 排除振听和无剩余枚数的牌种后，
两面听按可行的两面组合均分概率，其他听牌按可行的牌种均分概率。
"""

from __future__ import annotations

from riichi.tiles import is_terminal_or_honor
from simulator import Position

RYANMEN = tuple((suit * 9 + low, suit * 9 + low + 3) for suit in range(3) for low in range(6))

# 未听时打出幺九字的概率，听牌时更高。中间张是剩下的部分。
_P_EDGE = (0.40, 0.72, 0.72)


class SeatBelief:
    def __init__(self) -> None:
        self.prob = [0.92, 0.05, 0.03]
        self.discards = 0

    def see_riichi(self) -> None:
        self.prob[0] = 0.0
        rest = self.prob[1] + self.prob[2]
        if rest <= 0:
            self.prob[1], self.prob[2] = 0.62, 0.38
        else:
            self.prob[1] /= rest
            self.prob[2] /= rest

    def see_discard(self, kind: int) -> None:
        enter = min(0.45, 0.035 * (self.discards + 1))
        pred = [
            self.prob[0] * (1 - enter) + self.prob[1] * 0.06 + self.prob[2] * 0.10,
            self.prob[0] * (0.62 * enter) + self.prob[1] * 0.90 + self.prob[2] * 0.06,
            self.prob[0] * (0.38 * enter) + self.prob[1] * 0.04 + self.prob[2] * 0.84,
        ]
        edge = 1.0 if is_terminal_or_honor(kind) else 0.0
        like = [edge * p + (1 - edge) * (1 - p) for p in _P_EDGE]
        post = [pred[i] * like[i] for i in range(3)]
        total = sum(post)
        self.prob = [item / total for item in post] if total else [1.0, 0.0, 0.0]
        self.discards += 1


def rate_tables(furiten: set[int], remaining: list[int]) -> tuple[list[float], list[float]]:
    """返回两面听、其他听下 34 种牌各自的听牌概率。同一巡只算一次。"""
    ryanmen = [0.0] * 34
    other = [0.0] * 34
    alive = [i for i in range(34) if i not in furiten and remaining[i] > 0]
    if alive:
        share = 1.0 / len(alive)
        for kind in alive:
            other[kind] = share
    patterns = [
        pair
        for pair in RYANMEN
        if pair[0] not in furiten
        and pair[1] not in furiten
        and remaining[pair[0]] > 0
        and remaining[pair[1]] > 0
    ]
    if patterns:
        share = 1.0 / len(patterns)
        for left, right in patterns:
            ryanmen[left] += share
            ryanmen[right] += share
    return ryanmen, other


def infer_beliefs(game: Position) -> list[SeatBelief]:
    seats = [SeatBelief() for _ in range(4)]
    for seat, belief in enumerate(seats):
        for item in game.players[seat].river:
            belief.see_discard(item.tile.kind)
        if game.players[seat].riichi:
            belief.see_riichi()
    return seats
