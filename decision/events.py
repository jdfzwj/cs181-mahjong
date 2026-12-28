"""从牌谱估计安全通过当前弃牌后的四人结算和继续概率。

结算按本家的相对座次保存。支付、庄家连庄、立直棒转移均随假想场况重新计算。
没有记录到的候选由相近的向听、牌山余量和立直局面提供经验估计。
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import accumulate

from riichienv import Action, ActionType

from simulator import Position
from simulator.settlement import Table
from .value import RANK_FEATURES, rank_features

from simulator.settlement import Payment
from .state import Candidate

WALL_BANDS = (8, 19, 34, 49)
UKEIRE_BANDS = (4, 10)
ROLES = (*((mask, -1) for mask in range(16)),
         *((mask, payer) for payer in range(4) for mask in range(1, 16)
           if not mask & (1 << payer) and mask.bit_count() <= 2))

CALL_ACTIONS = (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN)
CALL_PRIORITY = {"chi": 1, "pon": 2, "daiminkan": 2}
RESPONSE_FEATURES = ("chi", "pon", "daiminkan", "distance_to_source", "live",
                     "tile_terminal_or_honor", "tile_aka", "tile_visible",
                     *(f"riichi_{i}" for i in range(1, 4)),
                     *(f"open_groups_{i}" for i in range(1, 4)))
RESPONSE_VALUE_FEATURES = (*RESPONSE_FEATURES, *RANK_FEATURES)


def response_features(position: Position, action: Action) -> tuple:
    from simulator.rules.tiles import is_terminal_or_honor

    tile, source = position.pending_tile, position.pending_actor
    opponents = [position.players[(position.player + rel) % 4] for rel in (1, 2, 3)]
    return (*(action.action_type == kind for kind in CALL_ACTIONS),
            (position.player - source) % 4, position.live_count / 70,
            is_terminal_or_honor(tile.kind), tile.aka, position.visible_counts()[tile.kind],
            *(player.riichi for player in opponents), *(len(player.melds) for player in opponents))


def response_value_features(position: Position, action: Action) -> tuple:
    """候选鸣牌被截断时的公开窗口特征与半庄场况。"""
    return (*response_features(position, action),
            *rank_features(Table.from_position(position), position.player))


def role_features(features, event: int) -> tuple:
    from .leaf import EVENTS

    return (*features, *(event == i for i in range(1, len(EVENTS))))


def role_allowed(event: str, mask: int, payer: int) -> bool:
    if event == "draw":
        return payer == -1
    if event == "opponent_tsumo":
        return payer == -1 and mask.bit_count() == 1 and mask != 1
    if event == "opponent_ron":
        return payer > 0 and mask > 0 and not mask & 1
    if event == "hero_deal_in":
        return payer == 0 and mask > 0
    return bool(mask & 1) and (payer > 0 or mask == 1 and payer == -1)


def draw_payment(mask: int, dealer: int) -> Payment:
    ready = mask.bit_count()
    change = ((0, 0, 0, 0) if ready in (0, 4) else
              tuple(3000 // ready if mask & (1 << seat) else -(3000 // (4 - ready))
                    for seat in range(4)))
    return Payment("draw", -1, bool(mask & (1 << dealer)), change)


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

    def record_ron(self, dealer: bool, riichi: bool, points: int, indicators: int = 1, *_) -> None:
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
