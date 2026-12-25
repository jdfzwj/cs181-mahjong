"""把局末结算映射到本局点数或最终顺位的期望效用。"""

from __future__ import annotations

import numpy as np

from simulator.settlement import Settlement, Table, ranks

from .predictors import Predictor

RANK_UTILITY = np.array([1.5, 0.5, -0.5, -1.5])
RANK_FEATURES = (
    "east1", "east2", "east3", "east4", "south1", "south2", "south3", "south4", "extension",
    "dealer_next0", "dealer_next1", "dealer_next2", "dealer_next3",
    "honba", "sticks", "seat", "score", "gap1", "gap2", "gap3", "closest_lead", "closest_deficit",
    "current_first", "current_second", "current_third",
    "gap1_late", "gap2_late", "gap3_late", "closest_lead_late", "closest_deficit_late",
)


def rank_features(table: Table, player: int) -> tuple:
    in_order = tuple(table.scores[(player + i) % 4] for i in range(4))
    gaps = tuple((in_order[0] - score) / 10000 for score in in_order[1:])
    lead = min((gap for gap in gaps if gap >= 0), default=0.0)
    deficit = max((gap for gap in gaps if gap <= 0), default=0.0)
    local_rank = ranks(table.scores)[player]
    late = min(table.kyoku, 8) / 8
    return (
        *(min(table.kyoku, 8) == i for i in range(9)),
        *((table.dealer - player) % 4 == i for i in range(4)),
        min(table.honba, 10), min(table.sticks, 10), player / 3, in_order[0] / 10000,
        *gaps, lead, deficit, *(local_rank == i for i in range(1, 4)),
        *(gap * late for gap in gaps), lead * late, deficit * late,
    )


class OutcomeValue:
    """按期望最终顺位或当局点数评估同一批结算分支。"""

    def __init__(self, model: Predictor, objective: str, player: int):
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
                new[key] = rank_features(following, self.player)
        if new:
            predictions = self.model.predict(list(new.values())) @ RANK_UTILITY
            self._cache.update(zip(new, map(float, predictions), strict=True))
        return [self._cache[table, result] for result in results]

    def current(self, table: Table) -> float:
        """评估当前场况进入后续半庄的期望效用。

        原生动作没有立即结算分支时，在线动作评估仍调用这个值作为全局场况
        基线，再叠加动作后的局中价值。
        """
        if self.objective == "points":
            return float(table.scores[self.player] / 1000)
        return float(self.model.predict([rank_features(table, self.player)])[0] @ RANK_UTILITY)
