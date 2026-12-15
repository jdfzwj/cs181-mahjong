"""旧线性 Q 专用的局势、攻防模式和特征缓存。"""

from __future__ import annotations

from decision import TurnView
from decision.risk import RiskModel
from riichi.scoring import ron_yaku
from riichi.tiles import EAST, counts_of, next_dora
from simulator import Discard

from .features import vector

MODES = {"进攻": 0, "平衡": 1, "防守": 2}


class FeatureRows:
    def __init__(self, view: TurnView):
        self.view = view
        self.game = view.game
        self.player = view.player
        self.risk = RiskModel(view.game)
        self._features: dict[tuple, list[float]] = {}
        self._visible = None
        self._mode_name: str | None = None
        self._dangerous: tuple[int, ...] | None = None

    def row(self, action: Discard) -> list[float]:
        candidate = self.view.describe(action)
        tile = candidate.tile
        key = (tile.kind, tile.aka, action.riichi)
        cached = self._features.get(key)
        if cached is not None:
            return cached
        risk = self.risk.estimate(tile.kind)
        game, player = self.game, self.player
        who = game.players[player]
        kind = tile.kind
        has_yaku = candidate.distance <= 0 and ron_yaku(game, candidate.hand, action.riichi or who.riichi)
        others = [game.scores[seat] for seat in range(4) if seat != player]
        gap = (max(others) - game.scores[player]) / 40000
        meld, own_river, opp_rivers, dora, indicators = self._tables()
        relative = [(player + offset) % 4 for offset in (1, 2, 3)]
        chances = risk.by_seat
        cached = vector(
            kind,
            tile.aka,
            action.riichi,
            who.riichi,
            counts_of(candidate.hand),
            candidate.ukeire,
            candidate.accept,
            candidate.distance,
            has_yaku,
            risk.probability,
            risk.loss,
            [chances[seat] for seat in relative],
            [kind in self.risk.furiten[seat] for seat in relative],
            meld,
            own_river,
            opp_rivers,
            dora,
            indicators,
            sum(item.aka for item in candidate.hand),
            [
                (
                    self.risk.beliefs[seat].prob[1],
                    self.risk.beliefs[seat].prob[2],
                    1.0 if game.players[seat].riichi else 0.0,
                )
                for seat in relative
            ],
            1.0 if player == game.dealer else 0.0,
            min(game.honba, 4) / 4,
            min(len(who.river), 18) / 18,
            1.0 if game.kyoku >= 4 else 0.0,
            max(-1.0, min(1.0, gap)),
            min(game.sticks, 4) / 4,
            max(-1.0, min(1.0, (game.scores[player] - 25000) / 50000)),
            1.0 if game.scores[player] >= max(game.scores) else 0.0,
            game.live_count / 70,
            len(who.melds) / 4,
            1.0 if all(group.kind == "ankan" for group in who.melds) else 0.0,
            EAST + (player - game.dealer) % 4,
            EAST + game.kyoku // 4,
            MODES[self.mode()],
        )
        self._features[key] = cached
        return cached

    def mode(self) -> str:
        if self._mode_name is not None:
            return self._mode_name
        plain = [action for action in self.view.actions if not action.riichi]
        tenpai = any(self.view.describe(action).distance <= 0 for action in plain)
        if not self._dangerous_seats():
            name = "进攻"
        elif (self._leading() and self.game.kyoku >= 4) or not tenpai:
            name = "防守"
        else:
            name = "平衡"
        self._mode_name = name
        return name

    def _dangerous_seats(self) -> tuple[int, ...]:
        if self._dangerous is not None:
            return self._dangerous
        seats = []
        for seat in range(4):
            if seat == self.player:
                continue
            belief = self.risk.beliefs[seat]
            if self.game.players[seat].riichi or belief.prob[1] + belief.prob[2] > belief.prob[0]:
                seats.append(seat)
        self._dangerous = tuple(seats)
        return self._dangerous

    def _leading(self) -> bool:
        ours = self.game.scores[self.player]
        others = [self.game.scores[seat] for seat in range(4) if seat != self.player]
        return ours >= max(others)

    def _tables(self):
        if self._visible is not None:
            return self._visible
        game, player = self.game, self.player
        who = game.players[player]
        meld = [0] * 34
        own_river = [0] * 34
        for group in who.melds:
            for tile in group.tiles:
                meld[tile.kind] += 1
        for item in who.river:
            own_river[item.tile.kind] += 1
        opp_rivers = []
        for offset in (1, 2, 3):
            counts = [0] * 34
            for item in game.players[(player + offset) % 4].river:
                counts[item.tile.kind] += 1
            opp_rivers.append(counts)
        dora = [0.0] * 34
        indicators = [0.0] * 34
        for marker in game.indicators:
            indicator = marker.kind
            indicators[indicator] = 1.0
            dora[next_dora(indicator)] = 1.0
        self._visible = (meld, own_river, opp_rivers, dora, indicators)
        return self._visible
