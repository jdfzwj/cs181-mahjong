"""决定哪些弃牌交给实验策略，并提供默认的 Expectimax 排序。

PostRiichi 只在对手已立直、本家未立直且有至少两个弃牌动作时调用实验策略，
其余弃牌交给 Greedy。默认的 Expectimax 会排除已有荣和役时的追立选项，
再按 ActionEvaluator 估计的局内净收益从高到低排序。
"""

from __future__ import annotations

from riichi.scoring import ron_yaku
from simulator import Discard

from .baseline import DiscardPolicy, Greedy
from .state import TurnView
from .utility import ActionEvaluator


class Expectimax(DiscardPolicy):
    """按局内期望点数排序，面对立直且已有荣和役时跳过追立。"""

    def rank(self, view: TurnView) -> list[Discard]:
        evaluator = ActionEvaluator(view)
        candidates = []
        for action in view.actions:
            if action.riichi and view.facing_riichi:
                candidate = view.describe(action)
                if candidate.distance <= 0 and ron_yaku(view.game, candidate.hand, False):
                    continue
            candidates.append(action)
        return sorted(candidates, key=lambda a: (-evaluator.value(a), view.kind(a)))

    def choose(self, view: TurnView) -> Discard:
        return self.rank(view)[0]


class PostRiichi(DiscardPolicy):
    """仅在对手已立直且本家仍能选择弃牌时切换策略。"""

    def __init__(self, strategy: DiscardPolicy | None = None):
        self.baseline = Greedy()
        self.strategy = strategy if strategy is not None else Expectimax()

    def choose(self, view: TurnView) -> Discard:
        if not view.post_riichi_choice:
            return self.baseline.choose(view)
        return self.strategy.choose(view)
