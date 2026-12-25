"""从本家可见的弃牌后状态估计安全通过这一张后的小局收益和半庄价值。"""

from dataclasses import dataclass

import numpy as np

from .hand_features import HandFeatures
from .hanchan import RANK_FEATURES, Table
from .threat import ThreatFeatures

BASE = (
    "live", "turn", "declare", "open", "riichi_count", "dealer_riichi", "melds_other",
    "distance", "ready", "one_away", "ukeire", "ukeire_types", "late_distance",
    "furiten", "ron_outs", "tsumo_outs", "ron_points", "tsumo_points", "dora", "yakuhai",
    "safe_stock", "safe_kinds", "exposed_stock", "suji_stock", "late_safe", *RANK_FEATURES,
)
FEATURES = (*BASE, "ready_right", "ready_across", "ready_left")
EVENTS = ("continue", "hero_win", "hero_deal_in", "opponent_tsumo", "opponent_ron", "draw", "abort")


class LeafFeatures(HandFeatures):
    def __init__(self, view, threat=None):
        super().__init__(view, threat or ThreatFeatures(view.game))
        pos = self.pos
        self.rank = Table.from_position(pos).rank_features(pos.player)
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

    def row(self, action):
        c = self.view.describe(action)
        hand = self.hand_value(action)
        pos, hero = self.pos, self.hero
        kinds = [t.kind for t in c.hand]
        safe = [k for k in kinds if self.stock[k][0]]
        dora = sum(self.doras[t.kind] + t.aka for t in c.hand)
        dora += sum(self.doras[t.kind] + t.aka for m in hero.melds for t in m.tiles)
        yakuhai = sum(kinds.count(k) >= 2 for k in self.yakuhai)
        yakuhai += sum(all(t.kind in self.yakuhai for t in m.tiles) for m in hero.melds)
        return (
            self.live, len(hero.river), action.riichi, sum(m.native.opened for m in hero.melds),
            len(self.riichis), pos.dealer in self.riichis,
            sum(len(p.melds) for p in pos.players) - len(hero.melds),
            c.distance, c.distance == 0, c.distance == 1, c.ukeire, sum(n > 0 for n in c.accept),
            (1 - self.live) * c.distance, hand.furiten, hand.ron_copies, hand.tsumo_copies,
            hand.ron_value / 1000, hand.tsumo_value / 1000, dora, yakuhai, len(safe), len(set(safe)),
            sum(self.stock[k][1] for k in kinds), sum(self.stock[k][2] for k in kinds),
            (1 - self.live) * len(safe), *self.rank,
        )

    def matrix(self, actions, ready):
        chances = tuple(ready[(self.pos.player + j) % 4] for j in range(1, 4))
        return np.asarray([(*self.row(a), *chances) for a in actions], dtype=np.float32)


@dataclass(frozen=True)
class LeafModel:
    points: object
    rank: object
    event: object

    def values(self, x, objective, current):
        if objective == "points":
            return current + 1000 * self.points.predict(x)
        return np.clip(self.rank.predict(x), -1.5, 1.5)
