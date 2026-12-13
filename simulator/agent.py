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

from riichienv import Action, ActionType, Conditions, HandEvaluator, calculate_shanten

from .belief import SeatBelief, rate_tables
from .features import vector
from .game import Choice, Discard, Position
from .match import Match
from .net import DiscardView, JudgmentNet, public_table
from .shanten import improving_tiles, shanten
from .tiles import EAST, Tile, counts_of, next_dora

MODES = {"进攻": 0, "平衡": 1, "防守": 2}


def play_hand(match: Match, agents: list, teacher=None, play_own: bool = False, tally: list | None = None):
    """从当前决策点打到本局结算。跨局状态由同一环境维护。"""
    if match.finished or len(agents) != 4:
        raise ValueError("需要未结束的对局和四家策略")
    pending = {}
    if teacher is not None:
        teacher.open()
    while True:
        choices = {}
        for seat, position in match.positions.items():
            if teacher is None:
                choice = choose_action(position, agents[seat], pending)
            else:
                shown = teacher.choose(match.observations[seat], position.actions)
                choice = _imitate(position, agents[seat], shown, play_own, tally)
            choices[seat] = choice
        result = match.step(choices)
        if teacher is not None and match.declaration is not None:
            teacher.observe(match.declaration)
        if result is not None:
            for seat, (score, features, group) in pending.items():
                agents[seat].update(features, group, float(result.scores[seat] - score), None)
            return result


def _imitate(game: Position, agent, shown: Choice, play_own: bool, tally) -> Choice:
    if not isinstance(shown, Discard) or not isinstance(agent, (LinearQ, JudgmentNet)):
        return shown
    view = TurnView(game, game.player, game.discards)
    if isinstance(agent, LinearQ) and agent.training:
        agent.learn(view.features(shown), [view.features(a) for a in view.actions if a != shown])
    elif isinstance(agent, JudgmentNet) and agent.learning:
        agent.learn(view, shown)
    elif play_own or tally is not None:
        picked = agent.choose(view)
        if tally is not None:
            tally[0] += picked == shown
            tally[1] += picked.uid == shown.uid
            tally[2] += 1
        if play_own:
            return picked
    return shown


def choose_action(game: Position, agent, pending=None) -> Choice:
    """命令行和牌桌共用的动作选择。策略只能接触本家观测。"""
    if hasattr(agent, "react"):
        return agent.react(game)
    player = game.player
    native = [a for a in game.actions if isinstance(a, Action)]
    for action in native:
        if action.action_type in (ActionType.RON, ActionType.TSUMO, ActionType.KYUSHU_KYUHAI):
            return action
    if not game.discards:
        return _answer(game, native)
    if native and (kan := _kan_action(game, native)) is not None:
        return kan
    view = TurnView(game, player, game.discards)
    if isinstance(agent, LinearQ) and agent.training and pending is not None:
        rows = [view.features(item) for item in view.actions]
        if player in pending:
            score, feats, group = pending[player]
            agent.update(feats, group, float(game.scores[player] - score), rows)
        chosen = agent.choose(view)
        pending[player] = (game.scores[player], view.features(chosen), rows)
        return chosen
    return agent.choose(view)


class RandomPolicy:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def react(self, game: Position) -> Choice:
        return self.rng.choice(game.actions)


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
        game = Match("single", kyoku=episode % 8, honba=episode % 3, seed=seed + episode)
        play_hand(game, agents)
        if episodes >= 100 and (episode + 1) % 100 == 0:
            print(f"{episode + 1}/{episodes}", flush=True)
    learner.training = False
    learner.epsilon = 0.0
    return learner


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
        self._remaining = _remaining(game)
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
        has_yaku = core["distance"] <= 0 and _ron_yaku(game, core["hand"], action.riichi or who.riichi)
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
        if riichi is not None and not _ron_yaku(self.game, self._core_of(best)["hand"], False):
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
                if core["distance"] <= 0 and _ron_yaku(self.game, core["hand"], False):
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
            total, mask = _ukeire(self.game, core["hand"], self.kind(action))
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


def _tenpai_value(game: Position, player: int, hand: list[Tile], declare: bool, discarded: int) -> float:
    use_riichi = declare or game.players[player].riichi
    ready = _waits(game, hand)
    remaining = _remaining(game, hand)
    remaining[discarded] = max(0, remaining[discarded] - 1)
    best = None
    ukeire = 0
    for kind in ready:
        scored = _score(game, hand, kind, use_riichi)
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


def _draw_value(game: Position, player: int, hand: list[Tile], discarded: int) -> float:
    remaining = _remaining(game, hand)
    remaining[discarded] = max(0, remaining[discarded] - 1)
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
            scored = _score(game, hand, kind, tsumo=True)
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
    extra = Tile(_extra_uid(hand, drawn))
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
        dama = _tenpai_value(game, player, left, False, discarded)
        if facing and dama > 0:
            best = max(best, dama)
            continue
        best = max(best, dama)
        who = game.players[player]
        if not who.riichi and all(not m.native.opened for m in who.melds) and game.scores[player] >= 1000:
            best = max(best, _tenpai_value(game, player, left, True, discarded))
    return best


def _progress(distance: int) -> float:
    if distance <= 1:
        return 80.0
    if distance == 2:
        return 30.0
    return 0.0


def _ron_yaku(game: Position, hand: list[Tile], riichi: bool) -> bool:
    for kind in _waits(game, hand):
        if _score(game, hand, kind, riichi) is not None:
            return True
    return False


def _ukeire(game: Position, hand: list[Tile], discarded: int | None = None) -> tuple[int, list[int]]:
    counts = counts_of(hand)
    remaining = _remaining(game, hand)
    if discarded is not None:
        remaining[discarded] = max(0, remaining[discarded] - 1)
    mask = improving_tiles(counts, remaining)
    return sum(mask), mask


def _waits(game: Position, hand: list[Tile]) -> list[int]:
    melds = [m.native for m in game.players[game.player].melds]
    return HandEvaluator([t.uid for t in hand], melds).get_waits()


def _extra_uid(hand: list[Tile], kind: int) -> int:
    # 对未知的下一张牌按普通牌估值，避免把每一张五都算成赤五。
    used = {t.uid for t in hand}
    return next(4 * kind + i for i in (1, 2, 3, 0) if 4 * kind + i not in used)


def _score(game: Position, hand: list[Tile], kind: int, riichi=False, tsumo=False):
    who = game.players[game.player]
    win = _extra_uid(hand, kind)
    evaluator = HandEvaluator([t.uid for t in hand] + [win], [m.native for m in who.melds])
    conditions = Conditions(
        tsumo=tsumo, riichi=riichi or who.riichi,
        player_wind=(game.player - game.dealer) % 4, round_wind=game.kyoku // 4,
    )
    result = evaluator.calc(win, [t.uid for t in game.indicators], conditions)
    return result if result.is_win else None


def _answer(game: Position, actions: list[Action]) -> Action:
    hand = [t.uid for t in game.players[game.player].hand]
    best = next(a for a in actions if a.action_type == ActionType.PASS)
    distance = calculate_shanten(hand)
    for action in actions:
        if action.action_type not in (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN):
            continue
        after = calculate_shanten([t for t in hand if t not in action.consume_tiles])
        if after < distance or (after == distance and action.action_type == ActionType.DAIMINKAN):
            best, distance = action, after
    return best


def _kan_action(game: Position, actions: list[Action]) -> Action | None:
    who = game.players[game.player]
    if who.riichi:
        return None
    hand = [t.uid for t in who.hand]
    base = calculate_shanten(hand)
    for action in actions:
        if action.action_type == ActionType.ANKAN:
            removed = action.consume_tiles
        elif action.action_type == ActionType.KAKAN:
            removed = [action.tile]
        else:
            continue
        if calculate_shanten([t for t in hand if t not in removed]) <= base:
            return action
    return None


def _remaining(game: Position, hand: list[Tile] | None = None) -> list[int]:
    return [4 - n for n in game.visible_counts(hand)]


def _without(game: Position, player: int, action: Discard) -> list[Tile]:
    return [tile for tile in game.players[player].hand if tile.uid != action.uid]


def _kind_of(game: Position, player: int, action: Discard) -> int:
    return _tile_by_uid(game.players[player], action.uid).kind


def _tile_by_uid(who, uid: int) -> Tile:
    for tile in who.hand:
        if tile.uid == uid:
            return tile
    raise KeyError(uid)


FEATURE_SCALE = 10.0


def _dot(weights: dict[int, float], features: list[float]) -> float:
    total = 0.0
    for index, value in enumerate(features):
        if value:
            total += weights.get(index, 0.0) * value / FEATURE_SCALE
    return total
