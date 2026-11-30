"""雀魂四人段位场规则模拟器。

只模拟对局规则和点数，不训练、不接出牌策略。
"""

from .game import Game, HandResult
from .match import Match
from .tiles import Tile, parse_tiles

__all__ = ["Game", "HandResult", "Match", "Tile", "parse_tiles"]
