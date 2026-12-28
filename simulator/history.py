"""压缩按时间排序的公开事件，追踪各家立直后通过的牌。

每个观测者维护独立快照，只使用事件类型、座位及公开弃牌。
其他家的摸牌与配牌完全不参与计算。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from riichienv.convert import mjai_to_tid

EMPTY = (0, 0, 0, 0)
MISSING = (-1, -1, -1, -1)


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
    river_lengths: tuple[int, int, int, int] = EMPTY
    declarations: tuple[int, int, int, int] = MISSING
    last_tedashi_index: tuple[int, int, int, int] = MISSING
    pending_reach: int = 0
    pending_discard: tuple[int, int] | None = None
    called_discards: tuple[frozenset[int], ...] = (frozenset(),) * 4
    open_call_actor: int | None = None
    kan_tile: int | None = None

    def advance(self, events: Iterable[dict]) -> PublicHistory:
        accepted = self.accepted
        passed = list(self.passed)
        ages = list(self.discards_since_change)
        ippatsu, double, discarded = self.ippatsu, self.double_riichi, self.discarded
        called, kan_actor, rinshan = self.called, self.kan_actor, self.rinshan
        lengths = list(self.river_lengths)
        declarations = list(self.declarations)
        tedashi = list(self.last_tedashi_index)
        pending_reach, pending = self.pending_reach, self.pending_discard
        called_discards = list(self.called_discards)
        open_call_actor = self.open_call_actor
        kan_tile = self.kan_tile
        for event in events:
            name = event["type"]
            if pending is not None and name in ("reach_accepted", "tsumo", "chi", "pon", "daiminkan", "ryukyoku"):
                source, uid = pending
                for seat in range(4):
                    if accepted & (1 << seat):
                        passed[seat] |= 1 << (uid // 4)
                if name in ("chi", "pon", "daiminkan"):
                    called_discards[source] |= {lengths[source] - 1}
                pending = None if name != "reach_accepted" else pending
            if name == "start_kyoku":
                accepted = 0
                passed[:] = EMPTY
                ages[:] = EMPTY
                ippatsu = double = discarded = 0
                called, kan_actor, rinshan = False, None, False
                lengths[:], declarations[:], tedashi[:] = EMPTY, MISSING, MISSING
                pending_reach, pending = 0, None
                called_discards = [frozenset()] * 4
                open_call_actor = None
                kan_tile = None
            elif name == "reach":
                seat_bit = 1 << event["actor"]
                pending_reach |= seat_bit
                if not called and not discarded & seat_bit:
                    double |= seat_bit
            elif name == "reach_accepted":
                seat_bit = 1 << event["actor"]
                pending_reach &= ~seat_bit
                accepted |= seat_bit
                ippatsu |= seat_bit
            elif name == "dahai":
                actor = event["actor"]
                discarded |= 1 << actor
                ippatsu &= ~(1 << actor)
                kan_actor = None
                kan_tile = None
                rinshan = False
                open_call_actor = None
                if pending_reach & (1 << actor) and declarations[actor] < 0:
                    declarations[actor] = lengths[actor]
                pending = (actor, mjai_to_tid(event["pai"]))
                for seat in range(4):
                    ages[seat] += 1
                if not event.get("tsumogiri", False):
                    ages[actor] = 0
                    tedashi[actor] = lengths[actor]
                lengths[actor] += 1
            elif name in ("chi", "pon", "daiminkan", "ankan", "kakan"):
                ages[event["actor"]] = 0
                called = True
                ippatsu = 0
                kan_actor = event["actor"] if name in ("daiminkan", "ankan", "kakan") else None
                if name == "kakan":
                    kan_tile = mjai_to_tid(event["pai"])
                elif name == "ankan":
                    kan_tile = mjai_to_tid(event["consumed"][0])
                open_call_actor = event["actor"] if name in ("chi", "pon") else None
                rinshan = False
            elif name == "tsumo":
                rinshan = kan_actor == event["actor"]
                kan_tile = None
                open_call_actor = None
        return PublicHistory(accepted, tuple(passed), tuple(ages), ippatsu, double,
                             discarded, called, kan_actor, rinshan, tuple(lengths),
                             tuple(declarations), tuple(tedashi), pending_reach, pending,
                             tuple(called_discards), open_call_actor, kan_tile)

    def safe_after_riichi(self, seat: int, kind: int) -> bool:
        return bool(self.passed[seat] & (1 << kind))


NO_HISTORY = PublicHistory()
