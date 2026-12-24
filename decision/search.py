"""估算候选弃牌未放铳时，本家继续进攻能获得多少点。

弃牌后已听牌时，attack_value 用剩余摸牌次数、有效待牌枚数和最高荣和点数估算收益。
未听牌时只向前看一次摸牌，按各牌种的未见枚数加权。
摸后能听牌就比较不同弃牌的收益，仍未听牌则按向听数给分。
"""

from __future__ import annotations

from riichi.scoring import extra_uid, score_win, waits
from riichi.shanten import shanten
from riichi.tiles import Tile, counts_of
from riichi.ukeire import remaining_counts
from simulator import Discard, Position

from .state import TurnView


def attack_value(view: TurnView, action: Discard) -> float:
    candidate = view.describe(action)
    if candidate.distance <= 0:
        return tenpai_value(view.game, view.player, candidate.hand, action.riichi, candidate.tile.kind)
    return draw_value(view.game, view.player, candidate.hand, candidate.tile.kind)


def tenpai_value(game: Position, player: int, hand: list[Tile], declare: bool, discarded: int) -> float:
    use_riichi = declare or game.players[player].riichi
    ready = waits(game, hand)
    remaining = remaining_counts(game, hand, discarded)
    best = None
    ukeire = 0
    for kind in ready:
        scored = score_win(game, hand, kind, use_riichi)
        if scored is None:
            continue
        ukeire += remaining[kind]
        points = scored.ron_agari + 300 * game.honba + 1000 * game.sticks
        if best is None or points > best:
            best = points
    if best is None or ukeire <= 0:
        return 0.0
    unseen = sum(remaining)
    draws = max(1, game.live_count // 4)
    safe = max(unseen - ukeire, 0) / unseen if unseen else 1.0
    chance = 1 - safe**draws
    if declare:
        return chance * (best + 1000) - 1000
    return chance * best


def draw_value(game: Position, player: int, hand: list[Tile], discarded: int) -> float:
    remaining = remaining_counts(game, hand, discarded)
    total = sum(remaining)
    counts = counts_of(hand)
    if total <= 0:
        return _progress(shanten(counts))
    acc = 0.0
    for kind, copies in enumerate(remaining):
        if copies <= 0:
            continue
        counts[kind] += 1
        distance = shanten(counts)
        if distance < 0:
            scored = score_win(game, hand, kind, tsumo=True)
            value = 0.0
            if scored is not None:
                value = scored.tsumo_agari_ko * (3 if player == game.dealer else 2)
                value += scored.tsumo_agari_oya + 300 * game.honba + 1000 * game.sticks
        elif distance == 0:
            value = _best_tenpai_after(game, player, hand, kind, discarded)
        else:
            value = _progress(distance)
        counts[kind] -= 1
        acc += copies * value
    return acc / total


def _best_tenpai_after(game: Position, player: int, hand: list[Tile], drawn: int, discarded: int) -> float:
    extra = Tile(extra_uid(hand, drawn))
    trial = hand + [extra]
    facing = any(seat != player and game.players[seat].riichi for seat in range(4))
    best = 0.0
    seen: set[int] = set()
    for tile in trial:
        if tile.kind in seen:
            continue
        seen.add(tile.kind)
        left = [item for item in trial if item is not tile]
        if shanten(counts_of(left)) > 0:
            continue
        dama = tenpai_value(game, player, left, False, discarded)
        if facing and dama > 0:
            best = max(best, dama)
            continue
        best = max(best, dama)
        who = game.players[player]
        if not who.riichi and all(not m.native.opened for m in who.melds) and game.scores[player] >= 1000:
            best = max(best, tenpai_value(game, player, left, True, discarded))
    return best


def _progress(distance: int) -> float:
    if distance <= 1:
        return 80.0
    if distance == 2:
        return 30.0
    return 0.0
