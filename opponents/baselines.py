"""用于对照的牌效、牌谱先验与随机策略。"""

from __future__ import annotations

import random

from decision.policy import DiscardPolicy
from decision.state import TurnView
from decision.actions import native_action_score, post_action_hand, post_action_melds
from riichienv import Action, ActionType
from simulator import Choice, Discard, Position
from simulator.rules.scoring import ron_yaku
from simulator.rules.shanten import shanten_with_melds
from simulator.rules.tiles import Tile, counts_of

from .risk import RiskModel


class DiscardPrior(DiscardPolicy):
    """队友的四项冻结先验。现物按至少一家立直家的牌河判定。"""

    def rank(self, view: TurnView) -> list[Discard]:
        safe = {
            item.tile.kind
            for seat, who in enumerate(view.game.players) if seat != view.player and who.riichi
            for item in who.river
        }
        draw = Tile(view.game.draw) if view.game.draw is not None else None

        def score(action: Discard) -> float:
            candidate = view.describe(action)
            tile = candidate.tile
            drawn = draw is not None and (tile.kind, tile.aka) == (draw.kind, draw.aka)
            return (
                -9 * candidate.distance + 0.15 * (candidate.ukeire / 10)
                + 4 * (tile.kind in safe) + 2 * drawn
            )

        # 同分时优先普通弃牌，再按牌号排序，避免依赖牌谱的动作顺序。
        return sorted(view.actions, key=lambda a: (-score(a), a.riichi, a.uid))

    def choose(self, view: TurnView) -> Discard:
        return self.rank(view)[0]


class RandomPolicy:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def react(self, game: Position) -> Choice:
        return self.rng.choice(game.actions)


class Greedy(DiscardPolicy):
    """优先降低向听，再最大化有效进张。牌效相同时沿用原有风险判定。"""

    def choose(self, view: TurnView) -> Discard:
        plain = [a for a in view.actions if not a.riichi]
        distance = min(view.describe(a).distance for a in plain)
        candidates = [a for a in plain if view.describe(a).distance == distance]
        best_count = max(view.describe(a).ukeire for a in candidates)
        tied = [a for a in candidates if view.describe(a).ukeire == best_count]
        if len(tied) == 1:
            best = tied[0]
        else:
            risk = RiskModel(view.game)
            best = min(tied, key=lambda a: (risk.estimate(view.kind(a)).loss, view.kind(a), a.uid))
        riichi = Discard(best.uid, riichi=True)
        if riichi in view.actions and not ron_yaku(view.game, view.describe(best).hand, False):
            return riichi
        return best

    def choose_all(self, game: Position, native: list[Action],
                   discards: list[Discard]) -> Choice | None:
        if not native and discards:
            return self.choose(TurnView.from_position(game))
        candidates = []
        view = TurnView.from_position(game) if discards else None
        if discards:
            for action in view.actions:
                candidate = view.describe(action)
                kind = candidate.tile.kind
                riichi_players = [who for who in game.players if who.riichi]
                safe = all(
                    kind in {item.tile.kind for item in who.river}
                    for who in riichi_players
                ) if riichi_players else False
                score = self._shape_score(candidate.distance, candidate.ukeire) + 0.4 * safe
                if action.riichi:
                    score += 0.2
                candidates.append((score, 1, action))
        for action in native:
            if action.action_type in (ActionType.RON, ActionType.TSUMO):
                score = 100.0
            elif action.action_type == ActionType.KYUSHU_KYUHAI:
                hand = game.players[game.player].hand
                distance = shanten_with_melds(hand, len(game.players[game.player].melds))
                score = 0.0 if distance >= 4 and game.live_count > 55 else -3.0
            elif action.action_type == ActionType.PASS:
                hand = game.players[game.player].hand
                distance, ukeire = self._shape(game, hand, len(game.players[game.player].melds))
                score = self._shape_score(distance, ukeire)
            elif action.action_type in (ActionType.CHI, ActionType.PON):
                score = self._after_call_score(game, action)
            else:
                hand = post_action_hand(game, action)
                melds = post_action_melds(game, action)
                distance, ukeire = self._shape(game, hand, melds)
                score = self._shape_score(distance, ukeire)
                if action.action_type in (ActionType.DAIMINKAN, ActionType.ANKAN, ActionType.KAKAN):
                    score += 0.1
                else:
                    score += native_action_score(game, action) * 0.02
            candidates.append((score, 0, action))
        return max(candidates, key=lambda item: (item[0], item[1], repr(item[2])))[2] if candidates else None

    @staticmethod
    def _shape_score(distance: int, ukeire: int) -> float:
        return -9 * distance + 0.15 * (ukeire / 10)

    @staticmethod
    def _shape(game: Position, hand: list, fixed_melds: int) -> tuple[int, int]:
        counts = counts_of(hand)
        distance = shanten_with_melds(counts, fixed_melds)
        visible = game.visible_counts()
        ukeire = 0
        for kind, seen in enumerate(visible):
            copies = max(0, 4 - seen)
            if copies and counts[kind] < 4:
                counts[kind] += 1
                if shanten_with_melds(counts, fixed_melds) < distance:
                    ukeire += copies
                counts[kind] -= 1
        return distance, ukeire

    def _after_call_score(self, game: Position, action: Action) -> float:
        hand = post_action_hand(game, action)
        melds = post_action_melds(game, action)
        candidates = []
        for tile in hand:
            remaining = hand.copy()
            remaining.remove(tile)
            distance, ukeire = self._shape(game, remaining, melds)
            candidates.append(self._shape_score(distance, ukeire))
        return (max(candidates) if candidates else -100.0) - 0.15


class PostRiichi(DiscardPolicy):
    """仅在对手已立直且本家仍能选择弃牌时切换策略。"""

    def __init__(self, strategy: DiscardPolicy | None = None):
        self.baseline = Greedy()
        if strategy is None:
            from .heuristic import Expectimax

            strategy = Expectimax()
        self.strategy = strategy

    def choose(self, view: TurnView) -> Discard:
        if not view.post_riichi_choice:
            return self.baseline.choose(view)
        return self.strategy.choose(view)

    def choose_all(self, game: Position, native: list[Action],
                   discards: list[Discard]) -> Choice | None:
        post = (bool(game.history.accepted)
                and not game.players[game.player].riichi
                and any(who.riichi for seat, who in enumerate(game.players) if seat != game.player))
        delegate = getattr(self.strategy, "choose_all", None)
        if post and delegate is not None:
            return delegate(game, native, discards)
        return None
