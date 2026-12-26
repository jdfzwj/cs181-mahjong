"""用 RiichiEnv 试算本家弃牌后能和哪些牌，以及每张牌能和多少点。

waits 列出待牌，ron_yaku 判断给定立直条件下是否至少有一种待牌能荣和。
score_win 试算指定牌的荣和或自摸得点，本场棒和供托由前瞻策略另计。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from riichienv import Action, ActionType, Conditions, HandEvaluator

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
    evaluator = HandEvaluator([t.uid for t in hand], [m.native for m in who.melds])
    conditions = Conditions(
        tsumo=tsumo, riichi=riichi or who.riichi,
        player_wind=(game.player - game.dealer) % 4, round_wind=game.kyoku // 4,
    )
    result = evaluator.calc(win, [t.uid for t in game.indicators], conditions)
    return result if result.is_win else None


def win_conditions(game: Position, *, tsumo: bool, riichi: bool | None = None) -> Conditions:
    who = game.players[game.player]
    history = game.history
    winbit = 1 << game.player
    if riichi is None:
        riichi = who.riichi
    return Conditions(
        tsumo=tsumo, riichi=riichi, double_riichi=riichi and bool(history.double_riichi & winbit),
        ippatsu=riichi and bool(history.ippatsu & winbit),
        haitei=tsumo and game.live_count <= 0 and not history.rinshan,
        houtei=not tsumo and game.live_count <= 0 and history.kan_actor is None,
        rinshan=tsumo and history.rinshan,
        chankan=not tsumo and history.kan_actor == game.pending_actor and history.kan_actor is not None,
        tsumo_first_turn=tsumo and not who.river and not history.called,
        player_wind=(game.player - game.dealer) % 4, round_wind=game.kyoku // 4,
    )


def visible_win(game: Position, action: Action, *, ura_indicators: list[int] | None = None):
    """按引擎相同的和牌前手牌计分。回放训练可以另传实际里宝牌。"""
    tsumo = action.action_type == ActionType.TSUMO
    tile = action.tile
    if tile is None:
        tile = game.draw if tsumo else game.pending_tile.uid
    own = game.players[game.player]
    tiles = [item.uid for item in own.hand]
    if tsumo:
        tiles.remove(tile)
    evaluator = HandEvaluator(tiles, [meld.native for meld in own.melds])
    return evaluator.calc(tile, [item.uid for item in game.indicators],
                          conditions=win_conditions(game, tsumo=tsumo), ura_indicators=ura_indicators)
