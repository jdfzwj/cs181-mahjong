"""用于训练和对照的简明攻防策略。估计安全度并按向听切换进攻权重。"""

from __future__ import annotations

from riichi.scoring import ron_yaku
from simulator import Discard

from .baseline import DiscardPolicy
from .state import TurnView


class GuardedDiscard(DiscardPolicy):
    """听牌尽量留住待牌，一向听绕打，较远时倾向保留防守储备。"""

    def choose(self, view: TurnView) -> Discard:
        pos = view.game
        rivals = [
            (seat, {row.tile.kind for row in p.river}) for seat, p in enumerate(pos.players)
            if seat != pos.player and p.riichi
        ]
        counts = pos.visible_counts()

        def risk(kind):
            if kind >= 27:
                own = 1
                base = (4 - max(0, counts[kind] - own)) / 3
            else:
                base = (0.55, 0.75, 0.9, 1.0, 1.0)[min(kind % 9, 8 - kind % 9)]
            total = 0.0
            for seat, river in rivals:
                if kind in river or pos.history.safe_after_riichi(seat, kind):
                    continue
                total += base * (1.35 if seat == pos.dealer else 1)
            return total

        plain = [a for a in view.actions if not a.riichi]
        nearest = min(view.describe(a).distance for a in plain)
        advance = (2.8, 1.1, 0.38)[min(max(nearest, 0), 2)]
        if nearest > 0 and pos.live_count <= 16:
            advance *= 0.57

        def value(action):
            c = view.describe(action)
            return -advance * (c.distance - nearest) + 0.05 * min(c.ukeire, 34) * advance - risk(c.tile.kind)

        best = max(plain, key=lambda a: (value(a), -a.uid))
        reach = Discard(best.uid, True)
        if (reach in view.actions and view.describe(best).ukeire >= 3
                and not ron_yaku(pos, view.describe(best).hand, False)):
            return reach
        return best
