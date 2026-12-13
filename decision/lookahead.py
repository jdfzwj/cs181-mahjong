"""按未见牌的剩余枚数估计进张、下一摸和听牌收益。"""

from __future__ import annotations

from riichienv import Conditions, HandEvaluator

from simulator import Position
from simulator.tiles import Tile, counts_of

from .shanten import improving_tiles, shanten


def tenpai_value(game: Position, player: int, hand: list[Tile], declare: bool, discarded: int) -> float:
    use_riichi = declare or game.players[player].riichi
    ready = _waits(game, hand)
    remaining = remaining_counts(game, hand)
    remaining[discarded] = max(0, remaining[discarded] - 1)
    best = None
    ukeire = 0
    for kind in ready:
        scored = _score(game, hand, kind, use_riichi)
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
    remaining = remaining_counts(game, hand)
    remaining[discarded] = max(0, remaining[discarded] - 1)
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
            scored = _score(game, hand, kind, tsumo=True)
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
    extra = Tile(_extra_uid(hand, drawn))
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


def ron_yaku(game: Position, hand: list[Tile], riichi: bool) -> bool:
    for kind in _waits(game, hand):
        if _score(game, hand, kind, riichi) is not None:
            return True
    return False


def ukeire(game: Position, hand: list[Tile], discarded: int | None = None) -> tuple[int, list[int]]:
    counts = counts_of(hand)
    remaining = remaining_counts(game, hand)
    if discarded is not None:
        remaining[discarded] = max(0, remaining[discarded] - 1)
    mask = improving_tiles(counts, remaining)
    return sum(mask), mask


def _waits(game: Position, hand: list[Tile]) -> list[int]:
    melds = [m.native for m in game.players[game.player].melds]
    return HandEvaluator([t.uid for t in hand], melds).get_waits()


def _extra_uid(hand: list[Tile], kind: int) -> int:
    # 对未知的下一张牌按普通牌估值，避免把每一张五都算成赤五。
    used = {t.uid for t in hand}
    return next(4 * kind + i for i in (1, 2, 3, 0) if 4 * kind + i not in used)


def _score(game: Position, hand: list[Tile], kind: int, riichi=False, tsumo=False):
    who = game.players[game.player]
    win = _extra_uid(hand, kind)
    evaluator = HandEvaluator([t.uid for t in hand] + [win], [m.native for m in who.melds])
    conditions = Conditions(
        tsumo=tsumo, riichi=riichi or who.riichi,
        player_wind=(game.player - game.dealer) % 4, round_wind=game.kyoku // 4,
    )
    result = evaluator.calc(win, [t.uid for t in game.indicators], conditions)
    return result if result.is_win else None


def remaining_counts(game: Position, hand: list[Tile] | None = None) -> list[int]:
    return [4 - n for n in game.visible_counts(hand)]
