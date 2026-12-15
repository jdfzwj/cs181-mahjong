"""按局内期望点数比较候选动作，尚未建模最终顺位。"""

from __future__ import annotations

from simulator import Discard

from .risk import RiskModel
from .search import attack_value
from .state import TurnView


class ActionEvaluator:
    def __init__(self, view: TurnView):
        self.view = view
        self.risk = RiskModel(view.game)
        self._values: dict[tuple[int, bool, bool], float] = {}

    def value(self, action: Discard) -> float:
        tile = self.view.describe(action).tile
        key = tile.kind, tile.aka, action.riichi
        if key not in self._values:
            risk = self.risk.estimate(tile.kind)
            attack = attack_value(self.view, action)
            # loss 已按放铳概率加权。只有未放铳时才计入后续进攻收益。
            self._values[key] = (1 - risk.probability) * attack - risk.loss
        return self._values[key]
