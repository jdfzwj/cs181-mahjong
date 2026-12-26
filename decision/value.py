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


def _rank_feature_batch(tables: list[Table], player: int) -> np.ndarray:
    """为大量局末分支生成和 rank_features 列序一致的场况表示。"""
    phase, dealer, honba, sticks = np.asarray(
        [(table.kyoku, table.dealer, table.honba, table.sticks) for table in tables],
    ).T
    phase = phase.clip(max=8)
    seats = (player + np.arange(1, 4)) % 4
    scores = np.asarray([table.scores for table in tables])
    own = scores[:, player]
    gaps = (own[:, None] - scores[:, seats]) / 10000
    # 同点时顺位按起家座次。零分差仍参与正负分差的选择。
    rank = 1 + ((gaps < 0) | ((gaps == 0) & (seats < player))).sum(axis=1)
    lead = np.where(gaps >= 0, gaps, np.inf).min(axis=1)
    deficit = np.where(gaps <= 0, gaps, -np.inf).max(axis=1)
    margins = np.column_stack((gaps, np.where(np.isfinite(lead), lead, 0),
                               np.where(np.isfinite(deficit), deficit, 0)))
    return np.column_stack((
        phase[:, None] == np.arange(9),
        (dealer[:, None] - player) % 4 == np.arange(4),
        honba.clip(max=10), sticks.clip(max=10), np.full(len(tables), player / 3), own / 10000,
        margins, rank[:, None] == np.arange(1, 4), margins * (phase[:, None] / 8),
    ))


class OutcomeValue:
    """按期望最终顺位或当局点数评估同一批结算分支。"""

    def __init__(self, model: Predictor, objective: str, player: int):
        if objective not in ("rank", "points"):
            raise ValueError("目标必须为 rank 或 points")
        self.model, self.objective, self.player = model, objective, player
        self._cache: dict[tuple[Table, Settlement], float] = {}
        self._following: dict[Table, float] = {}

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
            elif following in self._following:
                self._cache[key] = self._following[following]
            else:
                new.setdefault(following, []).append(key)
        if new:
            tables = list(new)
            rows = (_rank_feature_batch(tables, self.player) if len(tables) >= 32 else
                    [rank_features(following, self.player) for following in tables])
            predictions = self.model.predict(rows) @ RANK_UTILITY
            for following, estimate in zip(tables, predictions, strict=True):
                value = float(estimate)
                self._following[following] = value
                self._cache.update(dict.fromkeys(new[following], value))
        return [self._cache[table, result] for result in results]

    def current(self, table: Table) -> float:
        """以场况直接估计顺位效用，点数目标使用实际点数。"""
        if self.objective == "points":
            return float(table.scores[self.player])
        return float(self.model.predict([rank_features(table, self.player)])[0] @ RANK_UTILITY)
