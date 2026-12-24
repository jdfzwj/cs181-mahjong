"""把局末四家结算换算成下一局场况或终局顺位。

实战的规则裁决由 RiichiEnv 执行。搜索用这里的纯函数给假想四麻半庄结算估值，
包括连庄、供托、击飞、延长和同分座次。牌谱训练直接使用实际的下一局快照。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulator import Position

from .probability import Logistic

Scores = tuple[int, int, int, int]
RANK_UTILITY = np.array([1.5, 0.5, -0.5, -1.5])
RANK_FEATURES = (
    "east1", "east2", "east3", "east4", "south1", "south2", "south3", "south4", "extension",
    "dealer_next0", "dealer_next1", "dealer_next2", "dealer_next3",
    "honba", "sticks", "seat", "score", "gap1", "gap2", "gap3", "closest_lead", "closest_deficit",
    "current_first", "current_second", "current_third",
    "gap1_late", "gap2_late", "gap3_late", "closest_lead_late", "closest_deficit_late",
)


def seat_order(scores: Scores) -> list[int]:
    return sorted(range(4), key=lambda seat: (-scores[seat], seat))


def ranks(scores: Scores) -> Scores:
    order = seat_order(scores)
    return tuple(order.index(seat) + 1 for seat in range(4))


@dataclass(frozen=True, slots=True)
class Table:
    kyoku: int
    dealer: int
    honba: int
    sticks: int
    scores: Scores

    @classmethod
    def from_position(cls, pos: Position) -> Table:
        return cls(pos.kyoku, pos.dealer, pos.honba, pos.sticks, tuple(pos.scores))

    def rank_features(self, player: int) -> tuple:
        in_order = tuple(self.scores[(player + i) % 4] for i in range(4))
        gaps = tuple((in_order[0] - score) / 10000 for score in in_order[1:])
        lead = min((gap for gap in gaps if gap >= 0), default=0.0)
        deficit = max((gap for gap in gaps if gap <= 0), default=0.0)
        local_rank = ranks(self.scores)[player]
        late = min(self.kyoku, 8) / 8
        return (
            *(min(self.kyoku, 8) == i for i in range(9)),
            *((self.dealer - player) % 4 == i for i in range(4)),
            min(self.honba, 10), min(self.sticks, 10), player / 3, in_order[0] / 10000,
            *gaps, lead, deficit, *(local_rank == i for i in range(1, 4)),
            *(gap * late for gap in gaps), lead * late, deficit * late,
        )


@dataclass(frozen=True, slots=True)
class Settlement:
    """本局结算，kind 为 win、draw（荒牌流局）或 abort（途中流局）。"""

    scores: Scores
    sticks: int
    dealer_repeats: bool
    kind: str

    def advance(self, table: Table) -> tuple[Table | None, Scores]:
        """与当前引擎的四麻半庄终局条件对齐，返回下一局或最终四家点数。"""
        repeat = self.dealer_repeats
        order = seat_order(self.scores)
        wind, number = divmod(table.kyoku, 4)
        next_wind = wind + int(not repeat and table.dealer == 3)
        ended = min(self.scores) < 0
        if self.kind != "abort":
            if repeat:
                ended |= table.kyoku >= 7 and order[0] == table.dealer and self.scores[table.dealer] >= 30000
            else:
                ended |= next_wind >= 2 and (self.scores[order[0]] >= 30000 or next_wind > 2)
        if ended:
            final = tuple(score + (1000 * self.sticks if seat == order[0] else 0)
                          for seat, score in enumerate(self.scores))
            return None, final
        dealer = table.dealer if repeat else (table.dealer + 1) % 4
        kyoku = table.kyoku if repeat else (4 * next_wind + (number + 1) % 4)
        honba = table.honba + 1 if repeat or self.kind != "win" else 0
        return Table(kyoku, dealer, honba, self.sticks, self.scores), self.scores


class OutcomeValue:
    """按期望最终顺位或当局点数评估同一批结算分支。"""

    def __init__(self, model: Logistic, objective: str, player: int):
        if objective not in ("rank", "points"):
            raise ValueError("目标必须为 rank 或 points")
        self.model, self.objective, self.player = model, objective, player
        self._cache: dict[tuple[Table, Settlement], float] = {}

    def many(self, table: Table, results: list[Settlement]) -> list[float]:
        if self.objective == "points":
            return [result.scores[self.player] for result in results]
        new = {}
        for result in set(results):
            key = table, result
            if key in self._cache:
                continue
            following, final = result.advance(table)
            if following is None:
                self._cache[key] = 2.5 - ranks(final)[self.player]
            else:
                new[key] = following.rank_features(self.player)
        if new:
            predictions = self.model.predict(list(new.values())) @ RANK_UTILITY
            self._cache.update(zip(new, map(float, predictions), strict=True))
        return [self._cache[table, result] for result in results]
