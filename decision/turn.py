"""单次弃牌的牌效、风险、局势特征与候选缓存。"""

from __future__ import annotations

from riichienv import calculate_shanten

from simulator import Discard, Position
from simulator.tiles import EAST, Tile, counts_of, next_dora

from .belief import SeatBelief, rate_tables
from .encoding import DiscardView, public_table
from .features import vector
from .lookahead import draw_value, remaining_counts, ron_yaku, tenpai_value, ukeire

MODES = {"进攻": 0, "平衡": 1, "防守": 2}


class TurnView:
    """一次出牌决策里，信念、向听和危险度只算一遍。"""

    def __init__(self, game: Position, player: int, actions: list[Discard]):
        if player != game.player:
            raise ValueError("观测与行动者不匹配")
        self.game = game
        self.player = player
        self.actions = actions
        self._kinds = {action.uid: _kind_of(game, player, action) for action in actions}
        self._beliefs = _beliefs(game)
        self._furiten = [_furiten(game, seat) for seat in range(4)]
        self._pay = [_liability(game, seat) for seat in range(4)]
        self._remaining = remaining_counts(game)
        self._rates = [
            None if seat == player else rate_tables(self._furiten[seat], self._remaining) for seat in range(4)
        ]
        self._zero_rates: dict[int, list] = {}
        self._core: dict[tuple, dict] = {}
        self._features: dict[tuple, list] = {}
        self._values: dict[tuple, float] = {}
        self._chance_cache: dict[int, list[float]] = {}
        self._visible = None
        self._mode_name: str | None = None
        self._candidate_cache: dict[tuple, DiscardView] = {}
        self._public = None
        self._table: tuple[float, ...] | None = None
        self._dangerous: tuple[int, ...] | None = None

    def kind(self, action: Discard) -> int:
        return self._kinds[action.uid]

    def public(self):
        if self._public is None:
            self._public = public_table(self.game, self.player)
        return self._public

    def candidate(self, action: Discard) -> DiscardView:
        tile = _tile_by_uid(self.game.players[self.player], action.uid)
        key = (self.kind(action), tile.aka, action.riichi)
        cached = self._candidate_cache.get(key)
        if cached is not None:
            return cached
        hand = tuple(float(copies) for copies in counts_of(self._core_of(action)["hand"]))
        cached = DiscardView(
            self.public(),
            hand,
            self.kind(action),
            1.0 if tile.aka else 0.0,
            1.0 if action.riichi else 0.0,
            action.uid,
        )
        self._candidate_cache[key] = cached
        return cached

    def table(self) -> tuple[float, ...]:
        if self._table is not None:
            return self._table
        game, player = self.game, self.player
        scores = tuple(game.scores[(player + offset) % 4] / 25000.0 for offset in range(4))
        seat = [0.0] * 4
        seat[(player - game.dealer) % 4] = 1.0
        wind = [0.0] * 4
        wind[min(game.kyoku // 4, 3)] = 1.0
        self._table = scores + (
            float(game.kyoku),
            float(game.honba),
            float(game.sticks),
            1.0 if player == game.dealer else 0.0,
            *seat,
            *wind,
        )
        return self._table

    def features(self, action: Discard) -> list[float]:
        tile = _tile_by_uid(self.game.players[self.player], action.uid)
        key = (self.kind(action), tile.aka, action.riichi)
        cached = self._features.get(key)
        if cached is not None:
            return cached
        core = self._core_of(action)
        game, player = self.game, self.player
        who = game.players[player]
        kind = self.kind(action)
        has_yaku = core["distance"] <= 0 and ron_yaku(game, core["hand"], action.riichi or who.riichi)
        others = [game.scores[seat] for seat in range(4) if seat != player]
        gap = (max(others) - game.scores[player]) / 40000
        meld, own_river, opp_rivers, dora, indicators = self._tables()
        relative = [(player + offset) % 4 for offset in (1, 2, 3)]
        chances = self._seat_chances(kind)
        cached = vector(
            kind,
            tile.aka,
            action.riichi,
            who.riichi,
            counts_of(core["hand"]),
            self._ukeire(action),
            core["accept"],
            core["distance"],
            has_yaku,
            core["probability"],
            core["loss"],
            [chances[seat] for seat in relative],
            [kind in self._furiten[seat] for seat in relative],
            meld,
            own_river,
            opp_rivers,
            dora,
            indicators,
            sum(item.aka for item in core["hand"]),
            [
                (
                    self._beliefs[seat].prob[1],
                    self._beliefs[seat].prob[2],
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

    def greedy(self) -> Discard:
        plain = [action for action in self.actions if not action.riichi]
        best_distance = min(self._core_of(action)["distance"] for action in plain)
        best = None
        best_key = None
        for action in plain:
            core = self._core_of(action)
            if core["distance"] != best_distance:
                continue
            key = (-self._ukeire(action), core["loss"], self.kind(action), action.uid)
            if best_key is None or key < best_key:
                best_key = key
                best = action
        assert best is not None
        riichi = next((action for action in self.actions if action.riichi and action.uid == best.uid), None)
        if riichi is not None and not ron_yaku(self.game, self._core_of(best)["hand"], False):
            return riichi
        return best

    def mode(self) -> str:
        if self._mode_name is not None:
            return self._mode_name
        plain = [action for action in self.actions if not action.riichi]
        tenpai = any(self._core_of(action)["distance"] <= 0 for action in plain)
        if not self._dangerous_seats():
            name = "进攻"
        elif (self._leading() and self.game.kyoku >= 4) or not tenpai:
            name = "防守"
        else:
            name = "平衡"
        self._mode_name = name
        return name

    def search(self) -> Discard:
        facing = any(seat != self.player and self.game.players[seat].riichi for seat in range(4))
        best = None
        best_key = None
        for action in self.actions:
            if action.riichi and facing:
                core = self._core_of(action)
                if core["distance"] <= 0 and ron_yaku(self.game, core["hand"], False):
                    continue
            key = (self._value(action), -self.kind(action))
            if best_key is None or key > best_key:
                best_key = key
                best = action
        return best

    def _core_of(self, action: Discard) -> dict:
        tile = _tile_by_uid(self.game.players[self.player], action.uid)
        key = (self.kind(action), tile.aka)
        core = self._core.get(key)
        if core is not None:
            return core
        hand = _without(self.game, self.player, action)
        probability, loss = self._threat(self.kind(action))
        core = {
            "hand": hand,
            "distance": calculate_shanten([t.uid for t in hand]),
            "probability": probability,
            "loss": loss,
        }
        self._core[key] = core
        return core

    def _ukeire(self, action: Discard) -> int:
        core = self._core_of(action)
        if "ukeire" not in core:
            total, mask = ukeire(self.game, core["hand"], self.kind(action))
            core["ukeire"] = total
            core["accept"] = mask
        return core["ukeire"]

    def _value(self, action: Discard) -> float:
        tile = _tile_by_uid(self.game.players[self.player], action.uid)
        key = (self.kind(action), tile.aka, action.riichi)
        cached = self._values.get(key)
        if cached is not None:
            return cached
        core = self._core_of(action)
        if core["distance"] <= 0:
            leaf = tenpai_value(self.game, self.player, core["hand"], action.riichi, self.kind(action))
        else:
            leaf = draw_value(self.game, self.player, core["hand"], self.kind(action))
        cached = -core["loss"] + (1 - core["probability"]) * leaf
        self._values[key] = cached
        return cached

    def _dangerous_seats(self) -> tuple[int, ...]:
        if self._dangerous is not None:
            return self._dangerous
        seats = []
        for seat in range(4):
            if seat == self.player:
                continue
            belief = self._beliefs[seat]
            if self.game.players[seat].riichi or belief.prob[1] + belief.prob[2] > belief.prob[0]:
                seats.append(seat)
        self._dangerous = tuple(seats)
        return self._dangerous

    def _leading(self) -> bool:
        ours = self.game.scores[self.player]
        others = [self.game.scores[seat] for seat in range(4) if seat != self.player]
        return ours >= max(others)

    def _rates_for(self, kind: int):
        if self._remaining[kind] > 0:
            return self._rates
        cached = self._zero_rates.get(kind)
        if cached is None:
            remaining = self._remaining[:]
            remaining[kind] = 1
            cached = [
                None if seat == self.player else rate_tables(self._furiten[seat], remaining) for seat in range(4)
            ]
            self._zero_rates[kind] = cached
        return cached

    def _seat_chances(self, kind: int) -> list[float]:
        cached = self._chance_cache.get(kind)
        if cached is not None:
            return cached
        rates = self._rates_for(kind)
        chances = [0.0] * 4
        for seat in range(4):
            if seat == self.player or rates[seat] is None:
                continue
            ryanmen_rate, other_rate = rates[seat]
            chances[seat] = self._beliefs[seat].prob[1] * ryanmen_rate[kind] + self._beliefs[seat].prob[2] * other_rate[kind]
        self._chance_cache[kind] = chances
        return chances

    def _threat(self, kind: int) -> tuple[float, float]:
        probability = 0.0
        loss = 0.0
        for seat, chance in enumerate(self._seat_chances(kind)):
            if chance <= 0:
                continue
            probability += chance
            loss += chance * self._pay[seat]
        return min(probability, 1.0), loss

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


def _beliefs(game: Position) -> list[SeatBelief]:
    seats = [SeatBelief() for _ in range(4)]
    for seat, belief in enumerate(seats):
        for item in game.players[seat].river:
            belief.see_discard(item.tile.kind)
        if game.players[seat].riichi:
            belief.see_riichi()
    return seats


def _furiten(game: Position, seat: int) -> set[int]:
    who = game.players[seat]
    kinds = {item.tile.kind for item in who.river}
    thrown = len(who.river)
    for other in game.players:
        if other is who:
            continue
        if len(other.river) > thrown and other.river:
            kinds.add(other.river[-1].tile.kind)
    return kinds


def _liability(game: Position, seat: int) -> int:
    dealer = seat == game.dealer
    if game.players[seat].riichi:
        base = 2900 if dealer else 2000
    else:
        base = 1500 if dealer else 1000
    return base + 300 * game.honba


def _without(game: Position, player: int, action: Discard) -> list[Tile]:
    return [tile for tile in game.players[player].hand if tile.uid != action.uid]


def _kind_of(game: Position, player: int, action: Discard) -> int:
    return _tile_by_uid(game.players[player], action.uid).kind


def _tile_by_uid(who, uid: int) -> Tile:
    for tile in who.hand:
        if tile.uid == uid:
            return tile
    raise KeyError(uid)
