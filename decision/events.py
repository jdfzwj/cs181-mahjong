"""从牌谱估计安全通过当前弃牌后的四人结算和继续概率。

结算按本家的相对座次保存。支付、庄家连庄、立直棒转移均随假想场况重新计算。
没有记录到的候选由相近的向听、牌山余量和立直局面提供经验估计。
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate

from simulator import Position

from .hanchan import Scores, Settlement, Table
from .state import Candidate

WALL_BANDS = (8, 19, 34, 49)
UKEIRE_BANDS = (4, 10)


def context(pos: Position, candidate: Candidate, declare: bool) -> tuple[int, ...]:
    return (
        (pos.dealer - pos.player) % 4,
        min(2, max(0, candidate.distance)),
        bisect_right(WALL_BANDS, pos.live_count),
        sum(p.riichi for i, p in enumerate(pos.players) if i != pos.player),
        bisect_right(UKEIRE_BANDS, candidate.ukeire),
        int(declare),
    )


def backoff(key: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return key, (*key[:4], key[5]), key[:4], key[:3], key[:2], key[:1]


@dataclass(frozen=True, order=True, slots=True)
class Payment:
    """以本家为相对座次 0 的结算模板。

    base 不含本场和供托。honba 是每一本场的四家支付，reaches 是弃牌后
    新支付立直棒的座位。receiver 为 -1 时供托留在桌上。
    """

    kind: str
    receiver: int
    repeats: bool
    base: Scores
    honba: Scores = (0, 0, 0, 0)
    reaches: int = 0
    winners: int = 0
    payer: int = -1

    def apply(self, table: Table, player: int, accepted: int, declare: bool) -> Settlement:
        reaches = (self.reaches | int(declare)) & ~accepted
        pot = table.sticks + reaches.bit_count()
        scores = tuple(
            table.scores[seat] + self.base[rel] + table.honba * self.honba[rel]
            - 1000 * bool(reaches & (1 << rel)) + (1000 * pot if rel == self.receiver else 0)
            for seat in range(4) for rel in [(seat - player) % 4]
        )
        return Settlement(scores, pot if self.receiver < 0 else 0, self.repeats, self.kind)

    @property
    def event(self) -> str:
        if self.kind != "win":
            return self.kind
        if self.winners & 1:
            return "hero_win"
        if self.payer == 0:
            return "hero_deal_in"
        if self.payer < 0:
            return "opponent_tsumo"
        return "opponent_ron"

    def dump(self) -> list:
        return [self.kind, self.receiver, self.repeats, self.base, self.honba,
                self.reaches, self.winners, self.payer]

    @classmethod
    def load(cls, row: list) -> Payment:
        kind, receiver, repeats, base, honba, reaches, winners, payer = row
        return cls(kind, receiver, repeats, tuple(base), tuple(honba), reaches, winners, payer)


def representative[T](counts: Counter[T], limit: int) -> list[tuple[float, T]]:
    """确定性的加权分位采样。小分布保留全量，大分布用等质量区间代表。"""
    if not counts:
        return []
    items = sorted(counts.items())
    total = sum(counts.values())
    if len(items) <= limit:
        return [(count / total, item) for item, count in items]
    cdf = list(accumulate(count for _, count in items))
    samples = Counter(items[bisect_right(cdf, (i + 0.5) * total / limit)][0] for i in range(limit))
    return [(count / limit, item) for item, count in samples.items()]


class EventTable:
    def __init__(self):
        self.tail = defaultdict(Counter)
        self.soon = defaultdict(Counter)
        self.continues = Counter()
        self.payments = defaultdict(Counter)

    def record(self, key: tuple, payment: Payment, soon: bool, count: int = 1) -> None:
        for group in backoff(key):
            self.tail[group][payment] += count
            if soon:
                self.soon[group][payment] += count
            else:
                self.continues[group] += count

    def record_ron(self, dealer: bool, riichi: bool, points: int, indicators: int = 1) -> None:
        if points > 0:
            self.payments[int(dealer), int(riichi)][points] += 1
            self.payments[int(dealer), int(riichi), min(3, indicators)][points] += 1

    def dump(self) -> dict:
        return {
            "tail": [[key, [[p.dump(), count] for p, count in sorted(counter.items())]]
                     for key, counter in sorted(self.tail.items())],
            "soon": [[key, [[p.dump(), count] for p, count in sorted(counter.items())]]
                     for key, counter in sorted(self.soon.items())],
            "continues": sorted(self.continues.items()),
            "payments": [[key, sorted(counter.items())] for key, counter in sorted(self.payments.items())],
        }


class EventModel:
    def __init__(self, data: dict, *, minimum: int = 24):
        self.tail, self.soon = (
            {tuple(key): Counter({Payment.load(p): count for p, count in rows}) for key, rows in data[name]}
            for name in ("tail", "soon")
        )
        self.continues = {tuple(key): count for key, count in data["continues"]}
        self.payments = {tuple(key): Counter(dict(rows)) for key, rows in data["payments"]}
        self.sizes = {key: counts.total() for key, counts in self.tail.items()}
        if any(not self.sizes.get((dealer,)) for dealer in range(4)):
            raise ValueError("训练数据缺少一个相对庄位的安全弃牌样本")
        self.minimum = minimum
        self._safe_group = lru_cache(maxsize=1024)(self._estimate_group)
        self.conditional = lru_cache(maxsize=4096)(self._conditional)
        self.ron_amounts = lru_cache(maxsize=8)(self._ron_amounts)

    def key(self, key: tuple) -> tuple:
        buckets = backoff(key)
        return next((group for group in buckets if self.sizes.get(group, 0) >= self.minimum), buckets[-1])

    def safe(self, key: tuple, short: bool, limit: int) -> tuple[float, tuple[tuple[float, Payment], ...]]:
        """返回继续概率和无条件的小局结算分布，给定当前弃牌没有立即放铳。"""
        return self._safe_group(self.key(key), short, limit)

    def _estimate_group(self, group: tuple, short: bool, limit: int):
        if not short:
            return 0.0, tuple(representative(self.tail[group], limit))
        counts = self.soon.get(group, Counter())
        mass = counts.total() / self.sizes[group]
        return 1 - mass, tuple((mass * weight, payment) for weight, payment in representative(counts, limit))

    def _conditional(self, key, event, limit):
        """给定下次行动前的事件，在同庄位下逐级回退，保留四家点数的联合分布。"""
        fallback = None
        for group in backoff(key):
            counts = Counter({p: n for p, n in self.soon.get(group, {}).items() if p.event == event})
            if counts:
                fallback = counts
                if counts.total() >= self.minimum:
                    break
        return tuple(representative(fallback, limit)) if fallback else ()

    def _ron_amounts(self, dealer: bool, riichi: bool, indicators: int = 1) -> tuple[tuple[float, int], ...]:
        counts = self.payments.get((dealer, riichi, min(3, indicators)))
        if not counts or counts.total() < self.minimum:
            counts = self.payments.get((dealer, riichi))
        if counts:
            return tuple(representative(counts, 3))
        base = (3900, 7700) if dealer else (2600, 5200)
        return tuple((0.5, amount) for amount in base)
