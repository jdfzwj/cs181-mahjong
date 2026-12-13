"""别家听牌的概率。

每家三个状态：未听、两面听、其他听。弃牌是观测，用前向滤波更新。
两面听具体等哪一张，在还活着的 18 种两面里均匀分布。
某张牌被这家打出过，或者这一巡已经打出过，荣和概率就是 0。
"""

from __future__ import annotations

from simulator.tiles import is_terminal_or_honor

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


def wait_rate(kind: int, furiten: set[int], remaining: list[int], ryanmen: bool) -> float:
    """听这种形状时，听这张牌的概率。"""
    ryanmen_rate, other_rate = rate_tables(furiten, remaining)
    return ryanmen_rate[kind] if ryanmen else other_rate[kind]


def deal_in_prob(belief: SeatBelief, kind: int, furiten: set[int], remaining: list[int]) -> float:
    ryanmen_rate, other_rate = rate_tables(furiten, remaining)
    return belief.prob[1] * ryanmen_rate[kind] + belief.prob[2] * other_rate[kind]
