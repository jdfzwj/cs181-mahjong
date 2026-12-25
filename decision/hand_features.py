"""从合法候选的弃牌后手牌计算牌效、打点和防守储备。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from riichi.scoring import score_win, waits
from riichi.tiles import next_dora
from simulator import Discard

from .state import TurnView
from .threat import ThreatFeatures


@dataclass(frozen=True, slots=True)
class HandValue:
    ron_copies: int = 0
    tsumo_copies: int = 0
    ron_value: float = 0.0
    tsumo_value: float = 0.0
    furiten: bool = False


class HandFeatures:
    def __init__(self, view: TurnView, threat: ThreatFeatures):
        self.view = view
        self.pos = pos = view.game
        self.hero = pos.players[pos.player]
        self.threat = threat
        self.riichis = [seat for seat in range(4) if seat != pos.player and pos.players[seat].riichi]
        self.visible = threat.visible
        self.doras = Counter(next_dora(t.kind) for t in pos.indicators)
        self.hand_values = {}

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
                               t_total / max(1, tsumo_copies), furiten)
        self.hand_values[action] = result
        return result
