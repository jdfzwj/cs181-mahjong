"""出牌策略。

吃、碰、杠在没有老师时三家同一条规则。
学生是两层网络。第一层只看牌桌，按每家给出向听、听牌形和点棒。第二层读这三家和自己的手，对每张合法弃牌给一个偏好。
奖励是自己点数的变化，包含本场、立直棒和放铳，不是 +1 / -1。
线性 Q 的权重从 0 开始，特征按牌种展开。
有老师时，出牌、立直和鸣牌都按老师的选择走。学生学的是老师打出的那张牌。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .belief import SeatBelief, rate_tables
from .features import vector
from .game import (
    Ankan,
    Chi,
    Daiminkan,
    Discard,
    Game,
    Kakan,
    Kyuushu,
    Pass,
    Pon,
    Ron,
    Tsumo,
)
from .hand import waits
from .net import DiscardView, JudgmentNet, public_table
from .score import ron_points, tsumo_points
from .shanten import shanten
from .teacher import MortalClosed
from .tiles import EAST, Tile, aka_count, counts_of, next_dora
from .yaku import ScoreContext, score_hand


MODES = {"进攻": 0, "平衡": 1, "防守": 2}


def _sync_teacher(teacher, game: Game) -> None:
    try:
        teacher.sync(game)
    except MortalClosed:
        return


def play_hand(game: Game, agents: list, teacher=None, play_own: bool = False, tally: list | None = None) -> None:
    steps = 0
    pending: dict[int, tuple] = {}
    if teacher is not None:
        teacher.open(game)
    while not game.finished:
        steps += 1
        if steps > 500:
            raise RuntimeError("一局超过 500 步")
        actors = game.actors()
        if not actors:
            raise RuntimeError(f"没有行动者，阶段 {game.phase}")
        player = actors[0]
        actions = game.legal_actions(player)
        if not actions:
            raise RuntimeError(f"玩家 {player} 没有合法动作")
        if game.phase != "turn":
            if teacher is not None and not teacher.closed:
                game.act(player, teacher.call(game, player, actions))
                _sync_teacher(teacher, game)
            else:
                game.act(player, _answer(game, player, actions))
            continue
        if teacher is not None and not teacher.closed:
            agent = agents[player]
            shown = teacher.turn(game, player, actions)
            chosen = shown
            if isinstance(shown, Discard) and isinstance(agent, (LinearQ, JudgmentNet)):
                discards = [action for action in actions if isinstance(action, Discard)]
                view = TurnView(game, player, discards)
                if isinstance(agent, LinearQ) and agent.training:
                    others = [view.features(action) for action in discards if action != shown]
                    agent.learn(view.features(shown), others)
                elif isinstance(agent, JudgmentNet) and agent.learning:
                    agent.learn(view, shown)
                elif play_own:
                    chosen = agent.choose(view)
                    if tally is not None:
                        tally[0] += chosen == shown
                        tally[1] += chosen.uid == shown.uid
                        tally[2] += 1
                elif tally is not None and isinstance(agent, JudgmentNet):
                    picked = agent.choose(view)
                    tally[0] += picked == shown
                    tally[1] += picked.uid == shown.uid
                    tally[2] += 1
            game.act(player, chosen)
            _sync_teacher(teacher, game)
            continue
        if any(isinstance(action, Tsumo) for action in actions):
            game.act(player, Tsumo())
            continue
        if any(isinstance(action, Kyuushu) for action in actions):
            game.act(player, Kyuushu())
            continue
        kan = _kan_action(game, player, actions)
        if kan is not None:
            game.act(player, kan)
            continue
        discards = [action for action in actions if isinstance(action, Discard)]
        if not discards:
            raise RuntimeError(f"玩家 {player} 没有可打的牌")
        view = TurnView(game, player, discards)
        agent = agents[player]
        if isinstance(agent, LinearQ):
            rows = [view.features(item) for item in discards]
            if agent.training and player in pending:
                score0, feats, group = pending.pop(player)
                agent.update(feats, group, float(game.scores[player] - score0), rows)
            chosen = agent.choose(view)
            if agent.training:
                pending[player] = (game.scores[player], view.features(chosen), rows)
        else:
            chosen = agent.choose(view) if hasattr(agent, "choose") else view.greedy()
        game.act(player, chosen)
    for seat, (score0, feats, group) in pending.items():
        agent = agents[seat]
        if isinstance(agent, LinearQ) and agent.training:
            agent.update(feats, group, float(game.scores[seat] - score0), None)


class Greedy:
    def choose(self, view: "TurnView") -> Discard:
        return view.greedy()


class Expectimax:
    def choose(self, view: "TurnView") -> Discard:
        return view.search()


@dataclass
class LinearQ:
    alpha: float = 0.2
    gamma: float = 0.95
    epsilon: float = 0.0
    training: bool = False
    rng: random.Random | None = None

    def __post_init__(self) -> None:
        self.weights: dict[int, float] = {}
        self.rng = self.rng or random.Random()

    def choose(self, view: "TurnView") -> Discard:
        pool = [action for action in view.actions if isinstance(action, Discard)]
        if self.training and self.rng.random() < self.epsilon:
            return self.rng.choice(pool)
        best = pool[0]
        best_q = None
        for action in pool:
            value = _dot(self.weights, view.features(action))
            kind = view.kind(action)
            if best_q is None or value > best_q or (value == best_q and kind < view.kind(best)):
                best_q = value
                best = action
        return best

    def learn(self, shown: list[float], others: list[list[float]]) -> None:
        margin = 1.0
        for row in others:
            gap = _dot(self.weights, shown) - _dot(self.weights, row)
            if gap >= margin:
                continue
            step = self.alpha * (margin - gap)
            for index, value in enumerate(shown):
                if value:
                    self.weights[index] = self.weights.get(index, 0.0) + step * value
            for index, value in enumerate(row):
                if value:
                    self.weights[index] = self.weights.get(index, 0.0) - step * value

    def update(self, features: list[float], group: list[list[float]], reward: float, nxt: list[list[float]] | None) -> None:
        current = _dot(self.weights, features)
        nxt_q = 0.0 if not nxt else max(_dot(self.weights, row) for row in nxt)
        difference = reward + self.gamma * nxt_q - current
        for index, value in enumerate(features):
            if value:
                self.weights[index] = self.weights.get(index, 0.0) + self.alpha * difference * value / FEATURE_SCALE


def train(episodes: int, teacher, seed: int = 20261001) -> LinearQ:
    """对手和局数由调用者给定。评估时 training 为假，epsilon 为 0。"""
    rng = random.Random(seed)
    learner = LinearQ(training=True, rng=rng)
    for episode in range(episodes):
        learner.epsilon = 0.30 + (0.05 - 0.30) * episode / max(episodes - 1, 1)
        agents = [teacher, teacher, teacher, teacher]
        agents[episode % 4] = learner
        game = Game(kyoku=episode % 8, honba=episode % 3, dealer=episode % 4, rng=random.Random(seed + episode))
        play_hand(game, agents)
        if episodes >= 100 and (episode + 1) % 100 == 0:
            print(f"{episode + 1}/{episodes}", flush=True)
    learner.training = False
    learner.epsilon = 0.0
    return learner


class TurnView:
    """一次出牌决策里，信念、向听和危险度只算一遍。"""

    def __init__(self, game: Game, player: int, actions: list[Discard]):
        self.game = game
        self.player = player
        self.actions = actions
        self._kinds = {action.uid: _kind_of(game, player, action) for action in actions}
        self._beliefs = _beliefs(game)
        self._furiten = [_furiten(game, seat) for seat in range(4)]
        self._pay = [_liability(game, seat) for seat in range(4)]
        self._remaining = _remaining(game, player)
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
        has_yaku = core["distance"] <= 0 and _ron_yaku(game, player, core["hand"], action.riichi or who.riichi)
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
            len(game.live) / 70,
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
        if riichi is not None and not _ron_yaku(self.game, self.player, self._core_of(best)["hand"], False):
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
                if core["distance"] <= 0 and _ron_yaku(self.game, self.player, core["hand"], False):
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
            "distance": shanten(counts_of(hand), _melds_left(self.game, self.player)),
            "probability": probability,
            "loss": loss,
        }
        self._core[key] = core
        return core

    def _ukeire(self, action: Discard) -> int:
        core = self._core_of(action)
        if "ukeire" not in core:
            total, mask = _ukeire(self.game, self.player, core["hand"], self.kind(action))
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
            leaf = _tenpai_value(self.game, self.player, core["hand"], action.riichi, self.kind(action))
        else:
            leaf = _draw_value(self.game, self.player, core["hand"], self.kind(action))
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
        for index in range(game.n_dora):
            indicator = game.dead[5 + 2 * index].kind
            indicators[indicator] = 1.0
            dora[next_dora(indicator)] = 1.0
        self._visible = (meld, own_river, opp_rivers, dora, indicators)
        return self._visible


def _beliefs(game: Game) -> list[SeatBelief]:
    seats = [SeatBelief() for _ in range(4)]
    for seat, belief in enumerate(seats):
        for item in game.players[seat].river:
            belief.see_discard(item.tile.kind)
        if game.players[seat].riichi:
            belief.see_riichi()
    return seats


def _furiten(game: Game, seat: int) -> set[int]:
    who = game.players[seat]
    kinds = {item.tile.kind for item in who.river}
    thrown = len(who.river)
    for other in game.players:
        if other is who:
            continue
        if len(other.river) > thrown and other.river:
            kinds.add(other.river[-1].tile.kind)
    return kinds


def _liability(game: Game, seat: int) -> int:
    dealer = seat == game.dealer
    if game.players[seat].riichi:
        base = 2900 if dealer else 2000
    else:
        base = 1500 if dealer else 1000
    return base + 300 * game.honba


def _tenpai_value(game: Game, player: int, hand: list[Tile], declare: bool, discarded: int) -> float:
    use_riichi = declare or game.players[player].riichi
    ready = waits(hand, _melds_left(game, player))
    remaining = _remaining_hand(game, player, hand)
    remaining[discarded] = max(0, remaining[discarded] - 1)
    best = None
    ukeire = 0
    for kind in ready:
        scored = _score_ron(game, player, hand, kind, use_riichi)
        if scored is None:
            continue
        ukeire += remaining[kind]
        points = _ron_receive(game, player, scored)
        if best is None or points > best:
            best = points
    if best is None or ukeire <= 0:
        return 0.0
    unseen = sum(remaining)
    draws = max(1, len(game.live) // 4)
    safe = max(unseen - ukeire, 0) / unseen if unseen else 1.0
    chance = 1 - safe**draws
    if declare:
        return chance * (best + 1000) - 1000
    return chance * best


def _draw_value(game: Game, player: int, hand: list[Tile], discarded: int) -> float:
    remaining = _remaining_hand(game, player, hand)
    remaining[discarded] = max(0, remaining[discarded] - 1)
    total = sum(remaining)
    counts = counts_of(hand)
    n_melds = _melds_left(game, player)
    if total <= 0:
        return _progress(shanten(counts, n_melds))
    acc = 0.0
    for kind, copies in enumerate(remaining):
        if copies <= 0:
            continue
        counts[kind] += 1
        distance = shanten(counts, n_melds)
        if distance < 0:
            scored = _score_tsumo(game, player, hand, kind)
            value = _tsumo_receive(game, player, scored) if scored is not None else 0.0
        elif distance == 0:
            value = _best_tenpai_after(game, player, hand, kind, discarded, n_melds)
        else:
            value = _progress(distance)
        counts[kind] -= 1
        acc += copies * value
    return acc / total


def _best_tenpai_after(game: Game, player: int, hand: list[Tile], drawn: int, discarded: int, n_melds: int) -> float:
    extra = Tile(drawn, False, -2)
    trial = hand + [extra]
    facing = any(seat != player and game.players[seat].riichi for seat in range(4))
    best = 0.0
    seen: set[int] = set()
    for tile in trial:
        if tile.kind in seen:
            continue
        seen.add(tile.kind)
        left = [item for item in trial if item is not tile]
        if shanten(counts_of(left), n_melds) > 0:
            continue
        dama = _tenpai_value(game, player, left, False, discarded)
        if facing and dama > 0:
            best = max(best, dama)
            continue
        best = max(best, dama, _tenpai_value(game, player, left, True, discarded))
    return best


def _progress(distance: int) -> float:
    if distance <= 1:
        return 80.0
    if distance == 2:
        return 30.0
    return 0.0


def _ron_yaku(game: Game, player: int, hand: list[Tile], riichi: bool) -> bool:
    for kind in waits(hand, _melds_left(game, player)):
        if _score_ron(game, player, hand, kind, riichi) is not None:
            return True
    return False


def _ukeire(game: Game, player: int, hand: list[Tile], discarded: int | None = None) -> tuple[int, list[int]]:
    counts = counts_of(hand)
    n_melds = _melds_left(game, player)
    base = shanten(counts, n_melds)
    remaining = _remaining_hand(game, player, hand)
    if discarded is not None:
        remaining[discarded] = max(0, remaining[discarded] - 1)
    total = 0
    mask = [0] * 34
    for kind, copies in enumerate(remaining):
        if copies <= 0 or counts[kind] >= 4:
            continue
        counts[kind] += 1
        if shanten(counts, n_melds) < base:
            total += copies
            mask[kind] = copies
        counts[kind] -= 1
    return total, mask


def _score_ron(game: Game, player: int, hand: list[Tile], win_kind: int, riichi: bool):
    who = game.players[player]
    tiles = list(hand) + [Tile(win_kind, False, -1)]
    ctx = _context(game, player, tiles, win_kind, False, riichi or who.riichi)
    return score_hand(counts_of(tiles), [tile.kind for tile in tiles] + _meld_kinds(who), ctx)


def _score_tsumo(game: Game, player: int, hand: list[Tile], win_kind: int):
    who = game.players[player]
    tiles = list(hand) + [Tile(win_kind, False, -1)]
    ctx = _context(game, player, tiles, win_kind, True, who.riichi)
    return score_hand(counts_of(tiles), [tile.kind for tile in tiles] + _meld_kinds(who), ctx)


def _context(game, player, tiles, win_kind, is_tsumo, riichi) -> ScoreContext:
    who = game.players[player]
    indicators = tuple(game.dead[5 + 2 * index].kind for index in range(game.n_dora))
    return ScoreContext(
        win_kind=win_kind,
        is_tsumo=is_tsumo,
        seat_wind=EAST + (player - game.dealer) % 4,
        round_wind=EAST + game.kyoku // 4,
        riichi=riichi,
        double_riichi=who.double_riichi,
        ippatsu=who.ippatsu,
        dora_indicators=indicators,
        aka=aka_count(tiles) + aka_count(tile for meld in who.melds for tile in meld.tiles),
        open_melds=tuple(meld.view() for meld in who.melds),
    )


def _ron_receive(game: Game, player: int, scored) -> int:
    return ron_points(scored.han, scored.fu, scored.yakuman, player == game.dealer) + 300 * game.honba + 1000 * game.sticks


def _tsumo_receive(game: Game, player: int, scored) -> int:
    dealer_pay, child_pay = tsumo_points(scored.han, scored.fu, scored.yakuman, player == game.dealer)
    gain = 3 * dealer_pay if player == game.dealer else dealer_pay + 2 * child_pay
    return gain + 300 * game.honba + 1000 * game.sticks


def _answer(game: Game, player: int, actions: list):
    if any(isinstance(action, Ron) for action in actions):
        return next(action for action in actions if isinstance(action, Ron))
    if any(isinstance(action, Kyuushu) for action in actions):
        return next(action for action in actions if isinstance(action, Kyuushu))
    who = game.players[player]
    n_melds = 4 - len(who.melds)
    base = shanten(counts_of(who.hand), n_melds)
    best = next(action for action in actions if isinstance(action, Pass))
    best_distance = base
    called = game.pending_tile
    for action in actions:
        if isinstance(action, Daiminkan) and called is not None:
            hand = _drop_uids(who.hand, action.uids)
            distance = shanten(counts_of(hand), n_melds - 1)
            if distance <= best_distance:
                best, best_distance = action, distance
        elif isinstance(action, (Pon, Chi)) and called is not None:
            forbid = {called.kind} if isinstance(action, Pon) else _chi_forbid_from(game, player, action)
            hand = _drop_uids(who.hand, action.uids)
            distance = _best_discard_shanten(hand, n_melds - 1, forbid)
            if distance < best_distance:
                best, best_distance = action, distance
    return best


def _kan_action(game: Game, player: int, actions: list):
    who = game.players[player]
    if who.riichi:
        return None
    n_melds = 4 - len(who.melds)
    counts = counts_of(who.hand)
    base = min(
        shanten(_removed(counts, _kind_of(game, player, action)), n_melds)
        for action in actions
        if isinstance(action, Discard) and not action.riichi
    )
    for action in actions:
        if isinstance(action, Ankan):
            trial = counts[:]
            trial[action.kind] -= 4
            if shanten(trial, n_melds - 1) <= base:
                return action
        elif isinstance(action, Kakan):
            kind = _tile_by_uid(who, action.uid).kind
            trial = counts[:]
            trial[kind] -= 1
            if shanten(trial, n_melds - 1) <= base:
                return action
    return None


def _best_discard_shanten(hand: list[Tile], n_melds: int, forbid: set[int]) -> int:
    counts = counts_of(hand)
    best = 99
    seen = set()
    for tile in hand:
        if tile.kind in forbid or tile.kind in seen:
            continue
        seen.add(tile.kind)
        counts[tile.kind] -= 1
        best = min(best, shanten(counts, n_melds))
        counts[tile.kind] += 1
    return best


def _drop_uids(hand: list[Tile], uids: tuple[int, ...]) -> list[Tile]:
    gone = set(uids)
    return [tile for tile in hand if tile.uid not in gone]


def _chi_forbid_from(game: Game, player: int, action: Chi) -> set[int]:
    called = game.pending_tile.kind
    kinds = []
    for uid in action.uids:
        kinds.append(_tile_by_uid(game.players[player], uid).kind)
    low, mid, high = sorted((called, kinds[0], kinds[1]))
    forbid = {called}
    if called == low and high % 9 != 8 and high // 9 == (high + 1) // 9:
        forbid.add(high + 1)
    if called == high and low % 9 != 0 and low // 9 == (low - 1) // 9:
        forbid.add(low - 1)
    return forbid


def _remaining(game: Game, viewer: int) -> list[int]:
    return _remaining_hand(game, viewer, game.players[viewer].hand)


def _remaining_hand(game: Game, viewer: int, hand: list[Tile]) -> list[int]:
    seen = [0] * 34
    for tile in hand:
        seen[tile.kind] += 1
    for seat in game.players:
        for item in seat.river:
            seen[item.tile.kind] += 1
        for meld in seat.melds:
            for tile in meld.tiles:
                seen[tile.kind] += 1
    for index in range(game.n_dora):
        seen[game.dead[5 + 2 * index].kind] += 1
    return [4 - seen[index] for index in range(34)]


def _without(game: Game, player: int, action: Discard) -> list[Tile]:
    return [tile for tile in game.players[player].hand if tile.uid != action.uid]


def _kind_of(game: Game, player: int, action: Discard) -> int:
    return _tile_by_uid(game.players[player], action.uid).kind


def _tile_by_uid(who, uid: int) -> Tile:
    for tile in who.hand:
        if tile.uid == uid:
            return tile
    raise KeyError(uid)


def _removed(counts: list[int], kind: int) -> list[int]:
    trial = counts[:]
    trial[kind] -= 1
    return trial


def _melds_left(game: Game, player: int) -> int:
    return 4 - len(game.players[player].melds)


def _meld_kinds(who) -> list[int]:
    kinds = []
    for meld in who.melds:
        kinds.extend(tile.kind for tile in meld.tiles)
    return kinds


FEATURE_SCALE = 10.0


def _dot(weights: dict[int, float], features: list[float]) -> float:
    total = 0.0
    for index, value in enumerate(features):
        if value:
            total += weights.get(index, 0.0) * value / FEATURE_SCALE
    return total
