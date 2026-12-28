"""从本家可见的弃牌后状态估计安全通过这一张后的小局收益和半庄价值。"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from riichienv import Action, ActionType

from simulator import Choice, Discard
from simulator.rules.scoring import score_win, waits
from simulator.rules.tiles import Tile, next_dora
from simulator.settlement import Table

from .actions import ACTION_NAMES, action_name, post_action_hand, post_action_melds, post_action_shape
from .predictors import Predictor
from .state import TurnView
from .threat import ThreatFeatures
from .value import RANK_FEATURES, RANK_UTILITY, rank_features

BASE = (
    "live", "turn", "declare", "open", "riichi_count", "dealer_riichi", "melds_other",
    "distance", "ready", "one_away", "ukeire", "ukeire_types", "late_distance",
    "furiten", "ron_outs", "tsumo_outs", "ron_points", "tsumo_points", "dora", "yakuhai",
    "safe_stock", "safe_kinds", "exposed_stock", "suji_stock", "late_safe", *RANK_FEATURES,
)
FEATURES = (*BASE, "ready_right", "ready_across", "ready_left")
ACTION_CONTEXT = tuple(f"action_{name}" for name in ACTION_NAMES)
LEGACY_FULL_FEATURES = (*BASE, *ACTION_CONTEXT, *FEATURES[-3:])
ECHO_EXTRA_FEATURES = (
    "post_menzen", "menzen_lost", "riichi_available", "concealed_tiles",
    "safe_tiles_after", "safe_kinds_after", "common_safe_kinds", "safe_pair_kinds",
    "safe_right", "safe_across", "safe_left", "chiitoi_shanten",
)
V5_FULL_FEATURES = (*LEGACY_FULL_FEATURES, *ECHO_EXTRA_FEATURES)
FULL_FEATURES = (*BASE, *ACTION_CONTEXT, *ECHO_EXTRA_FEATURES, *FEATURES[-3:])
EVENTS = ("continue", "hero_win", "hero_deal_in", "opponent_tsumo", "opponent_ron", "draw", "abort")
TABLE_COLUMNS = slice(BASE.index(RANK_FEATURES[0]), len(BASE))


@dataclass(frozen=True, slots=True)
class HandValue:
    ron_copies: int = 0
    tsumo_copies: int = 0
    ron_value: float = 0.0
    tsumo_value: float = 0.0
    furiten: bool = False


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    tile: Tile
    hand: list[Tile]
    distance: int
    ukeire: int
    accept: tuple[int, ...]


class LeafFeatures:
    def __init__(self, view: TurnView, threat: ThreatFeatures | None = None):
        threat = threat or ThreatFeatures(view.game)
        self.view = view
        self.pos = pos = view.game
        self.hero = pos.players[pos.player]
        self.threat = threat
        self.riichis = [seat for seat in range(4) if seat != pos.player and pos.players[seat].riichi]
        self.visible = threat.visible
        self.doras = Counter(next_dora(t.kind) for t in pos.indicators)
        self.hand_values = {}
        self.rank = rank_features(Table.from_position(pos), pos.player)
        self.live = pos.live_count / 70
        self.yakuhai = {31, 32, 33, 27 + pos.kyoku // 4, 27 + (pos.player - pos.dealer) % 4}
        self.stock = {}
        for t in self.hero.hand:
            k = t.kind
            safe = all(self.threat.guaranteed_safe(j, t) for j in self.riichis)
            suji = k < 27 and all(any(
                0 <= k % 9 + off < 9 and k + off in self.threat.discarded[j]
                for off in (-3, 3)) for j in self.riichis)
            self.stock[k] = (safe, not safe and not suji and self.visible[k] <= 2, suji)

    def native_candidate(self, action: Action) -> ActionCandidate:
        hand = post_action_hand(self.pos, action)
        proxy = (self.pos.pending_tile or (Tile(hand[0].uid) if hand else Tile(0)))
        distance, ukeire, accepted, _ = post_action_shape(self.pos, action, hand=hand,
                                                          visible=self.visible)
        return ActionCandidate(proxy, hand, int(distance), round(ukeire * 20),
                               (1,) * round(accepted * 10))

    def hand_value(self, action: Choice) -> HandValue:
        if not isinstance(action, Discard):
            return HandValue()
        if action in self.hand_values:
            return self.hand_values[action]
        pos, candidate = self.pos, self.view.describe(action)
        result = HandValue()
        if candidate.distance == 0:
            ready = waits(pos, candidate.hand)
            furiten = any(kind in self.threat.discarded[pos.player] or kind == candidate.tile.kind for kind in ready)
            ron_copies = tsumo_copies = 0
            r_total = t_total = 0.0
            for kind in ready:
                available = max(0, 4 - self.visible[kind])
                if not available:
                    continue
                ron = None if furiten else score_win(pos, candidate.hand, kind, action.riichi)
                tsumo = score_win(pos, candidate.hand, kind, action.riichi, tsumo=True)
                rp = ron.ron_agari if ron else 0
                if tsumo is None:
                    tp = (0, 0)
                else:
                    tp = (tsumo.tsumo_agari_ko, tsumo.tsumo_agari_oya)
                if rp:
                    ron_copies += available
                    r_total += rp * available
                if any(tp):
                    tsumo_copies += available
                    t_total += (3 * tp[0] if pos.player == pos.dealer else 2 * tp[0] + tp[1]) * available
            result = HandValue(ron_copies, tsumo_copies, r_total / max(1, ron_copies),
                               t_total / max(1, tsumo_copies), furiten)
        self.hand_values[action] = result
        return result

    def echo_row(self, action: Choice, hand: list[Tile], *, opened: bool, distance: int,
                 corrected: bool) -> tuple:
        """返回适用于所有 ECHO 主动动作的公开结构与防守特征。"""
        riichi_seats = self.riichis
        relative_seats = [(self.pos.player + offset) % 4 for offset in (1, 2, 3)]
        safe_by_seat = tuple(
            sum(self.threat.guaranteed_safe(seat, tile) for tile in hand) / 14
            if seat in riichi_seats else 0.0
            for seat in relative_seats
        )
        safe_kinds_by_seat = [
            {tile.kind for tile in hand if self.threat.guaranteed_safe(seat, tile)}
            for seat in riichi_seats
        ]
        common = set.intersection(*safe_kinds_by_seat) if safe_kinds_by_seat else set()
        counts = Counter(tile.kind for tile in hand)
        safe_pairs = sum(count >= 2 for kind, count in counts.items() if kind in common)
        current_menzen = not any(m.native.opened for m in self.hero.melds)
        chiitoi = 8
        if current_menzen and not opened and (not corrected or post_action_melds(self.pos, action) == 0):
            distinct = sum(count > 0 for count in counts.values())
            pairs = sum(count >= 2 for count in counts.values())
            chiitoi = 6 - pairs + max(0, 7 - distinct)
        post_menzen = current_menzen and not opened
        menzen_lost = current_menzen and opened
        if corrected:
            menzen_lost |= (self.pos.history.open_call_actor == self.pos.player and
                            sum(group.native.opened for group in self.hero.melds) == 1)
            riichi_available = (post_menzen and not self.hero.riichi
                                and not (isinstance(action, Discard) and action.riichi)
                                and distance == 0 and self.pos.live_count >= 4
                                and self.pos.scores[self.pos.player] >= 1000)
            safe_tiles = sum(counts[kind] for kind in common) / 14
        else:
            riichi_available = any(choice.riichi for choice in self.view.actions)
            safe_tiles = sum(safe_by_seat)
        return (
            int(post_menzen), int(menzen_lost),
            int(riichi_available), len(hand) / 14, safe_tiles,
            len(set().union(*(set(values) for values in safe_kinds_by_seat))) / 34
            if safe_kinds_by_seat else 0.0,
            len(common) / 34, safe_pairs / 7, *safe_by_seat, chiitoi,
        )

    def row(self, action: Choice, *, full: bool = False, extended: bool = False, corrected: bool = False):
        c = self.view.describe(action) if isinstance(action, Discard) else self.native_candidate(action)
        hand = self.hand_value(action)
        pos, hero = self.pos, self.hero
        kinds = [t.kind for t in c.hand]
        safe = [k for k in kinds if self.stock.get(k, (
            all(self.threat.guaranteed_safe(j, c.tile) for j in self.riichis),
            False, False))[0]]
        dora = sum(self.doras[t.kind] + t.aka for t in c.hand)
        dora += sum(self.doras[t.kind] + t.aka for m in hero.melds for t in m.tiles)
        yakuhai = sum(kinds.count(k) >= 2 for k in self.yakuhai)
        yakuhai += sum(all(t.kind in self.yakuhai for t in m.tiles) for m in hero.melds)
        if isinstance(action, Action):
            new_meld = set()
            if action.action_type in (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN):
                new_meld.update(action.consume_tiles)
                if self.pos.pending_tile is not None:
                    new_meld.add(self.pos.pending_tile.uid)
            elif action.action_type == ActionType.ANKAN:
                new_meld.update(action.consume_tiles)
                if action.tile is not None:
                    new_meld.add(action.tile)
            elif action.action_type == ActionType.KAKAN and action.tile is not None:
                new_meld.add(action.tile)
            dora += sum(self.doras[Tile(uid).kind] + Tile(uid).aka for uid in new_meld)
            if (action.action_type != ActionType.KAKAN and new_meld
                    and all(Tile(uid).kind in self.yakuhai for uid in new_meld)):
                yakuhai += 1
        declare = isinstance(action, Discard) and action.riichi
        opened = (not isinstance(action, Discard)
                  and action.action_type in (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN))
        row = (
            self.live, len(hero.river), declare, sum(m.native.opened for m in hero.melds) + opened,
            len(self.riichis), pos.dealer in self.riichis,
            sum(len(p.melds) for p in pos.players) - len(hero.melds),
            c.distance, c.distance == 0, c.distance == 1, c.ukeire, sum(n > 0 for n in c.accept),
            (1 - self.live) * c.distance, hand.furiten, hand.ron_copies, hand.tsumo_copies,
            hand.ron_value / 1000, hand.tsumo_value / 1000, dora, yakuhai, len(safe), len(set(safe)),
            sum(self.stock.get(k, (False, False, False))[1] for k in kinds),
            sum(self.stock.get(k, (False, False, False))[2] for k in kinds),
            (1 - self.live) * len(safe), *self.rank,
        )
        if full:
            kind = action_name(action)
            row = (*row, *(kind == name for name in ACTION_NAMES))
        if extended:
            row = (*row, *self.echo_row(action, c.hand, opened=opened, distance=c.distance,
                                       corrected=corrected))
        return row

    def matrix(self, actions, ready, *, full: bool = False, extended: bool = False, corrected: bool = False):
        chances = tuple(ready[(self.pos.player + j) % 4] for j in range(1, 4))
        return np.asarray([(*self.row(a, full=full, extended=extended, corrected=corrected), *chances)
                           for a in actions],
                          dtype=np.float32)


@dataclass(frozen=True)
class LeafModel:
    points: Predictor
    rank: Predictor
    event: Predictor
    extended: bool = False
    corrected: bool = False

    def values(self, x, objective, current):
        if objective == "points":
            return current + 1000 * self.points.predict(x)
        return np.clip(self.rank.predict(x), -1.5, 1.5)


@dataclass(frozen=True)
class RankResidual:
    """用局中手牌与威胁特征修正同一张桌况的半庄价值。"""

    rank: Predictor
    correction: Predictor

    @staticmethod
    def baseline(rank: Predictor, features: np.ndarray) -> np.ndarray:
        return rank.predict(features[..., TABLE_COLUMNS]) @ RANK_UTILITY

    def predict(self, features) -> np.ndarray:
        rows = np.asarray(features)
        if rows.ndim == 2:
            # 同一决策的候选动作通常共享场况。
            unique, inverse = np.unique(rows[:, TABLE_COLUMNS], axis=0, return_inverse=True)
            baseline = (self.rank.predict(unique) @ RANK_UTILITY)[inverse]
        else:
            baseline = self.baseline(self.rank, rows)
        return np.clip(baseline + self.correction.predict(rows), -1.5, 1.5)
