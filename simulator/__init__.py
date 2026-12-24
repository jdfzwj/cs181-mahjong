"""连接四家策略与 RiichiEnv 对局引擎。

用 Match(seed=44).play(agents) 跑一个固定种子的半庄。每家策略实现 react(position)，
从当前座位可见的 Position.actions 中返回一个合法动作。
"""

from .match import HandResult, Match, Policy
from .position import Choice, Discard, Position

__all__ = ["Choice", "Discard", "HandResult", "Match", "Policy", "Position"]
