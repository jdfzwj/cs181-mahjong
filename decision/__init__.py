"""受测模型共用的弃牌策略接口与决策状态。"""

from .policy import DiscardPolicy
from .state import TurnView

__all__ = ["DiscardPolicy", "TurnView"]
