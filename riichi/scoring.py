"""借助 RiichiEnv 判断待牌、役种及假设和牌时的得点。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from riichienv import Conditions, HandEvaluator

from .tiles import Tile

if TYPE_CHECKING:
    from simulator import Position


def ron_yaku(game: Position, hand: list[Tile], riichi: bool) -> bool:
    for kind in waits(game, hand):
        if score_win(game, hand, kind, riichi) is not None:
            return True
    return False


def waits(game: Position, hand: list[Tile]) -> list[int]:
    melds = [m.native for m in game.players[game.player].melds]
    return HandEvaluator([t.uid for t in hand], melds).get_waits()


def extra_uid(hand: list[Tile], kind: int) -> int:
    # 对未知的下一张牌按普通牌估值，避免把每一张五都算成赤五。
    used = {t.uid for t in hand}
    return next(4 * kind + i for i in (1, 2, 3, 0) if 4 * kind + i not in used)


def score_win(game: Position, hand: list[Tile], kind: int, riichi=False, tsumo=False):
    who = game.players[game.player]
    win = extra_uid(hand, kind)
    evaluator = HandEvaluator([t.uid for t in hand] + [win], [m.native for m in who.melds])
    conditions = Conditions(
        tsumo=tsumo, riichi=riichi or who.riichi,
        player_wind=(game.player - game.dealer) % 4, round_wind=game.kyoku // 4,
    )
    result = evaluator.calc(win, [t.uid for t in game.indicators], conditions)
    return result if result.is_win else None
