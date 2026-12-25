"""用手写攻防估值排序弃牌，供牌谱一致率诊断。"""

from __future__ import annotations

from decision.policy import DiscardPolicy
from decision.state import TurnView
from simulator import Discard, Position
from simulator.rules.scoring import extra_uid, ron_yaku, score_win, waits
from simulator.rules.shanten import shanten
from simulator.rules.tiles import Tile, counts_of
from simulator.rules.ukeire import remaining_counts

from .risk import RiskModel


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
