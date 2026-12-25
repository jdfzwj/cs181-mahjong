"""从合法候选的弃牌后手牌计算牌效、打点和防守储备。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from riichi.scoring import score_win, waits
from riichi.tiles import Tile, next_dora
from simulator import Discard

from .state import TurnView
from .threat import ThreatFeatures, ThreatModel

FEATURES = (
    "live", "dealer", "open", "riichis", "opponent_open", "dealer_riichi", "opponent_tenpai",
    "shanten0", "shanten1", "shanten2", "shanten3plus", "relative_shanten", "ukeire",
    "kinds_ukeire", "ukeire_tenpai", "ukeire_shanten1", "ukeire_shanten2", "early_ukeire",
    "dead_or_furiten", "tsumo_only", "ron_copies", "tsumo_copies", "ron_value", "tsumo_value",
    "ron_opportunities", "self_draw_opportunities", "points_with_yaku", "retained_dora",
    "all_safe_reserve", "least_risk_reserve", "second_risk_reserve", "own_riichi", "late",
    "opp_ron_prob", "opp_risk_sum", "opp_dealer_ron_prob", "opp_riichi_ron_prob", "risk_if_tsumogiri",
    "own_yakuhai", "tanyao_possible", "lower_rank_gap", "higher_rank_gap",
    "tenpai_late", "defense_late", "ron_value_wait", "tsumo_value_wait",
)
INDEX = {name: i for i, name in enumerate(FEATURES)}


@dataclass(frozen=True, slots=True)
class HandValue:
    ron_copies: int = 0
    tsumo_copies: int = 0
    ron_value: float = 0.0
    tsumo_value: float = 0.0
    furiten: bool = False
    wins: tuple = ()


class MoveFeatures:
    def __init__(self, view: TurnView, opponent: ThreatModel, *, public_safety: bool = True):
        self.view = view
        self.pos = pos = view.game
        self.hero = pos.players[pos.player]
        self.actions = view.actions
        self.tiles = [view.describe(action).tile for action in self.actions]
        self.threat = ThreatFeatures(pos)
        self.riichis = [seat for seat in range(4) if seat != pos.player and pos.players[seat].riichi]
        self.visible = self.threat.visible
        self.ready, self.risk = opponent.estimate(pos, self.tiles)
        for index, tile in enumerate(self.tiles):
            for seat in self.riichis:
                if public_safety and pos.history.safe_after_riichi(seat, tile.kind):
                    self.risk[index, seat] = 0
        self.any_risk = 1 - np.prod(1 - self.risk, axis=1)
        self.risk_by_kind = {tile.kind: probability for tile, probability in zip(self.tiles, self.any_risk, strict=True)}
        self.indices = {action: index for index, action in enumerate(self.actions)}
        self.min_distance = min(view.describe(a).distance for a in view.actions)
        self.doras = Counter(next_dora(t.kind) for t in pos.indicators)
        self.hand_values = {}
        self._rows = {}
        current = pos.scores[pos.player]
        higher = [score - current for seat, score in enumerate(pos.scores) if seat != pos.player and score > current]
        lower = [current - score for seat, score in enumerate(pos.scores) if seat != pos.player and score <= current]
        self.gaps = min(lower, default=30000) / 10000, min(higher, default=30000) / 10000

    def hand_value(self, action: Discard) -> HandValue:
        if action in self.hand_values:
            return self.hand_values[action]
        pos, candidate = self.pos, self.view.describe(action)
        result = HandValue()
        if candidate.distance == 0:
            ready = waits(pos, candidate.hand)
            furiten = any(kind in self.threat.discarded[pos.player] or kind == candidate.tile.kind for kind in ready)
            ron_copies = tsumo_copies = 0
            r_total = t_total = 0.0
            winning = []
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
                if rp or any(tp):
                    winning.append((kind, available, rp, tp))
            result = HandValue(ron_copies, tsumo_copies, r_total / max(1, ron_copies),
                               t_total / max(1, tsumo_copies), furiten, tuple(winning))
        self.hand_values[action] = result
        return result

    def row(self, action: Discard) -> tuple[float, ...]:
        if action in self._rows:
            return self._rows[action]
        pos, player = self.pos, self.pos.player
        live = pos.live_count / 70
        late = max(0, 0.5 - live)
        candidate = self.view.describe(action)
        hand = self.hand_value(action)
        opened = sum(m.native.opened for m in self.hero.melds)
        dora = sum(self.doras[t.kind] + t.aka for t in candidate.hand)
        dora += sum(self.doras[t.kind] + t.aka for group in self.hero.melds for t in group.tiles)
        reserves = sorted(self.risk_by_kind.get(t.kind, 0.15) for t in candidate.hand)
        safe = sum(
            all(t.kind in self.threat.discarded[seat] or pos.history.safe_after_riichi(seat, t.kind)
                for seat in self.riichis)
            for t in candidate.hand
        )
        risk = self.risk[self.indices[action]]
        toss = self.risk_by_kind.get(Tile(pos.draw).kind, 0.0) if pos.draw is not None else 0.0
        distance = candidate.distance
        honor = {31, 32, 33, 27 + pos.kyoku // 4, 27 + (player - pos.dealer) % 4}
        yakuhai = sum(all(t.kind in honor for t in m.tiles) for m in self.hero.melds)
        yakuhai += sum(n >= 2 for kind, n in Counter(t.kind for t in candidate.hand).items() if kind in honor)
        row = (
            live, player == pos.dealer, opened, len(self.riichis), sum(len(p.melds) for p in pos.players)
            - len(self.hero.melds), pos.dealer in self.riichis, sum(self.ready),
            *(distance == i for i in (0, 1, 2)), distance >= 3,
            min(4, max(0, distance - self.min_distance)),
            candidate.ukeire / 20, sum(n > 0 for n in candidate.accept) / 10,
            candidate.ukeire / 8 if distance == 0 else 0,
            candidate.ukeire / 20 if distance == 1 else 0,
            candidate.ukeire / 20 if distance == 2 else 0, live * candidate.ukeire / 20,
            distance == 0 and (hand.furiten or not hand.tsumo_copies), not hand.ron_copies and hand.tsumo_copies > 0,
            hand.ron_copies / 8, hand.tsumo_copies / 8, hand.ron_value / 8000, hand.tsumo_value / 8000,
            hand.ron_copies * live / 8, hand.tsumo_copies * live / 8, hand.ron_value > 0, dora,
            min(safe, 6), reserves[0], reserves[min(1, len(reserves) - 1)], action.riichi, late,
            self.any_risk[self.indices[action]], sum(risk), risk[pos.dealer],
            sum(risk[seat] for seat in self.riichis), toss, min(yakuhai, 4),
            not any(t.kind >= 27 or t.kind % 9 in (0, 8) for m in self.hero.melds for t in m.tiles),
            *self.gaps, (distance == 0) * late, min(safe, 6) * late,
            hand.ron_value * hand.ron_copies / 64000, hand.tsumo_value * hand.tsumo_copies / 64000,
        )
        self._rows[action] = row
        return row
