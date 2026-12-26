"""压缩按时间排序的公开事件，追踪各家立直后通过的牌。

每个观测者维护独立快照，只使用事件类型、座位及公开弃牌。
其他家的摸牌与配牌完全不参与计算。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from riichienv.convert import mjai_to_tid

EMPTY = (0, 0, 0, 0)


@dataclass(frozen=True, slots=True)
class PublicHistory:
    accepted: int = 0
    passed: tuple[int, int, int, int] = EMPTY
    discards_since_change: tuple[int, int, int, int] = EMPTY
    ippatsu: int = 0
    double_riichi: int = 0
    discarded: int = 0
    called: bool = False
    kan_actor: int | None = None
    rinshan: bool = False

    def advance(self, events: Iterable[dict]) -> PublicHistory:
        accepted = self.accepted
        passed = list(self.passed)
        ages = list(self.discards_since_change)
        ippatsu, double, discarded = self.ippatsu, self.double_riichi, self.discarded
        called, kan_actor, rinshan = self.called, self.kan_actor, self.rinshan
        for event in events:
            name = event["type"]
            if name == "start_kyoku":
                accepted = 0
                passed[:] = EMPTY
                ages[:] = EMPTY
                ippatsu = double = discarded = 0
                called, kan_actor, rinshan = False, None, False
            elif name == "reach":
                seat_bit = 1 << event["actor"]
                if not called and not discarded & seat_bit:
                    double |= seat_bit
            elif name == "reach_accepted":
                seat_bit = 1 << event["actor"]
                accepted |= seat_bit
                ippatsu |= seat_bit
            elif name == "dahai":
                actor = event["actor"]
                discarded |= 1 << actor
                ippatsu &= ~(1 << actor)
                kan_actor = None
                rinshan = False
                bit = 1 << (mjai_to_tid(event["pai"]) // 4)
                for seat in range(4):
                    if accepted & (1 << seat):
                        passed[seat] |= bit
                    ages[seat] += 1
                if not event.get("tsumogiri", False):
                    ages[actor] = 0
            elif name in ("chi", "pon", "daiminkan", "ankan", "kakan"):
                ages[event["actor"]] = 0
                called = True
                ippatsu = 0
                kan_actor = event["actor"] if name in ("daiminkan", "ankan", "kakan") else None
                rinshan = False
            elif name == "tsumo":
                rinshan = kan_actor == event["actor"]
        return PublicHistory(accepted, tuple(passed), tuple(ages), ippatsu, double,
                             discarded, called, kan_actor, rinshan)

    def safe_after_riichi(self, seat: int, kind: int) -> bool:
        return bool(self.passed[seat] & (1 << kind))


NO_HISTORY = PublicHistory()
