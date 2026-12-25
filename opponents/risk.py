"""估计本家打出某种牌时，各家荣和的概率和本家损失的期望点数。

RiskModel.estimate(kind) 根据每家的听牌状态分布和待牌概率表估算荣和概率。
总放铳概率取各家概率之和，上限为 1。赔付点数由庄闲、立直状态和本场数估算。
返回的 loss 已按各家荣和概率加权，可直接从进攻收益中扣除。
"""

from __future__ import annotations

from dataclasses import dataclass

from simulator.rules.tiles import is_terminal_or_honor
from simulator.rules.ukeire import remaining_counts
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


@dataclass(frozen=True, slots=True)
class Risk:
    probability: float
    loss: float
    by_seat: tuple[float, ...]


class RiskModel:
    """一轮只推断一次对手状态，按牌种缓存估计。"""

    def __init__(self, game: Position):
        self.beliefs = infer_beliefs(game)
        self.furiten = [_furiten(game, seat) for seat in range(4)]
        self._pay = [_liability(game, seat) for seat in range(4)]
        self._remaining = remaining_counts(game)
        self._player = game.player
        self._rates = self._tables(self._remaining)
        self._cache: dict[int, Risk] = {}

    def _tables(self, remaining: list[int]):
        return [
            None if seat == self._player else rate_tables(self.furiten[seat], remaining)
            for seat in range(4)
        ]

    def estimate(self, kind: int) -> Risk:
        if kind in self._cache:
            return self._cache[kind]
        rates = self._rates
        if self._remaining[kind] <= 0:
            # 最后一张在自己手里，打出时仍有可能被荣和。
            remaining = self._remaining.copy()
            remaining[kind] = 1
            rates = self._tables(remaining)
        chances = [0.0] * 4
        for seat, table in enumerate(rates):
            if table is None:
                continue
            ryanmen, other = table
            _, p_ryanmen, p_other = self.beliefs[seat].prob
            chances[seat] = p_ryanmen * ryanmen[kind] + p_other * other[kind]
        # 保留原有近似。各家概率之和截断到 1，损失按每家单独加权。
        loss = sum(p * pay for p, pay in zip(chances, self._pay))
        risk = Risk(min(sum(chances), 1.0), loss, tuple(chances))
        self._cache[kind] = risk
        return risk


def _furiten(game: Position, seat: int) -> set[int]:
    who = game.players[seat]
    kinds = {item.tile.kind for item in who.river}
    thrown = len(who.river)
    for other in game.players:
        if other is who:
            continue
        if len(other.river) > thrown and other.river:
            kinds.add(other.river[-1].tile.kind)
    return kinds


def _liability(game: Position, seat: int) -> int:
    dealer = seat == game.dealer
    if game.players[seat].riichi:
        base = 2900 if dealer else 2000
    else:
        base = 1500 if dealer else 1000
    return base + 300 * game.honba
