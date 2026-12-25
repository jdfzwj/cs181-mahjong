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

    def advance(self, events: Iterable[dict]) -> PublicHistory:
        accepted = self.accepted
        passed = list(self.passed)
        ages = list(self.discards_since_change)
        for event in events:
            name = event["type"]
            if name == "start_kyoku":
                accepted = 0
                passed[:] = EMPTY
                ages[:] = EMPTY
            elif name == "reach_accepted":
                accepted |= 1 << event["actor"]
            elif name == "dahai":
                actor = event["actor"]
                bit = 1 << (mjai_to_tid(event["pai"]) // 4)
                for seat in range(4):
                    if accepted & (1 << seat):
                        passed[seat] |= bit
                    ages[seat] += 1
                if not event.get("tsumogiri", False):
                    ages[actor] = 0
            elif name in ("chi", "pon", "daiminkan", "ankan", "kakan"):
                ages[event["actor"]] = 0
        return PublicHistory(accepted, tuple(passed), tuple(ages))

    def safe_after_riichi(self, seat: int, kind: int) -> bool:
        return bool(self.passed[seat] & (1 << kind))


NO_HISTORY = PublicHistory()
