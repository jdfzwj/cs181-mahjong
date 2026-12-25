"""提供可直接参加半庄对战的策略，以及自定义弃牌策略的接口。

用 Greedy 跑基线，用 PostRiichi(strategy) 只替换面对立直时的弃牌决策。
编写新策略时继承 DiscardPolicy，在 choose(view) 中从 view.actions 选一个动作。
"""

from .agent import Expectimax, PostRiichi
from .baseline import DiscardPolicy, DiscardPrior, Greedy, RandomPolicy
from .state import TurnView
from .choice import ChoiceModel, ChoicePostRiichi, HybridPostRiichi

__all__ = ["ChoiceModel", "ChoicePostRiichi", "DiscardPolicy", "DiscardPrior", "Expectimax", "Greedy",
           "HybridPostRiichi", "PostRiichi", "RandomPolicy", "TurnView"]
