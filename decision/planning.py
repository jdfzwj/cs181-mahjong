"""有限深度 Expectimax。比较本家合法弃牌及原生动作，搜索四人结算和未来机会。

每个机会节点先处理当前弃牌的荣和，再使用牌谱条件事件估计。最浅层将
局末分支使用半庄价值，截断分支使用局中价值。增加深度时展开下一次自己的决策。
有限采样会忽略没有展开的对手细节，实战仍由 RiichiEnv 执行完整规则。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from riichienv import check_riichi_candidates
from riichienv import Action, ActionType

from riichienv.convert import tid_to_mjai

from simulator.rules.scoring import score_win, visible_win, waits
from simulator.rules.tiles import RED, Tile
from simulator import Discard, Position
from simulator.position import River

from simulator.settlement import Payment, Table

from .events import ROLES, context, draw_payment, representative, role_allowed, role_features
from .actions import features as action_features, native_action_score
from .leaf import EVENTS, LeafFeatures
from .model import PlanningModel
from .payment import BasePaymentModel, base_from_result, base_points, merge_ron, win_payment
from .policy import DiscardPolicy
from .state import Candidate, TurnView
from .value import OutcomeValue


@dataclass(frozen=True)
class SearchConfig:
    depth: int = 1
    payment_samples: int = 16
    draw_samples: int = 2
    max_nodes: int = 1400
    budget_ms: float | None = 100.
    bounded_prune: bool = True

    def __post_init__(self):
        if not 1 <= self.depth <= 3 or min(self.payment_samples, self.draw_samples, self.max_nodes) < 1:
            raise ValueError("深度在 1 到 3 之间，分支预算为正数")
        if self.budget_ms is not None and self.budget_ms <= 0:
            raise ValueError("时间预算必须为正")


@dataclass
class ActionEstimate:
    action: Discard
    value: float
    by_seat: tuple[float, ...]
    deal_in: float
    branches: dict[str, float]
    pruned: bool = False


@dataclass
class Plan:
    actions: list[ActionEstimate]
    depth: int
    nodes: int
    pruned: int
    p_tenpai: tuple[float, ...]


class BudgetExpired(Exception):
    pass


def _accepted(pos: Position) -> int:
    return sum(1 << ((seat - pos.player) % 4) for seat, who in enumerate(pos.players) if who.riichi)


def _draws(pos: Position, child: Candidate, limit: int) -> list[tuple[float, int]]:
    """给定已等到下次弃牌，从未见牌按枚数抽样，排除已在事件分支计入的自摸。"""
    visible = pos.visible_counts()
    all_known = {
        tile.uid for player in pos.players
        for tile in [*player.hand, *(r.tile for r in player.river),
                     *(tile for meld in player.melds for tile in meld.tiles)]
    } | {tile.uid for tile in pos.indicators}
    ready = set(waits(pos, child.hand)) if child.distance == 0 else set()
    counts = Counter()
    for kind, count in enumerate(visible):
        unseen = max(0, 4 - count)
        if not unseen:
            continue
        if kind in ready and score_win(pos, child.hand, kind, tsumo=True) is not None:
            continue
        red = 4 * kind
        if red in RED and red not in all_known:
            counts[red] = 1
            unseen -= 1
        if unseen:
            normal = next((red + index for index in range(4)
                           if red + index not in all_known and red + index not in RED), None)
            if normal is not None:
                counts[normal] = unseen
    return representative(counts, limit)


def _next_view(pos: Position, candidate: Candidate, draw: int) -> TurnView:
    hero = pos.players[pos.player]
    players = pos.players.copy()
    hand = candidate.hand + [Tile(draw)]
    players[pos.player] = replace(
        hero, hand=hand, river=[*hero.river, River(candidate.tile)],
        last_tedashi=candidate.tile if candidate.tile.uid != pos.draw else hero.last_tedashi,
    )
    wall = max(0, pos.live_count - 4)
    uids = [tile.uid for tile in hand]
    reach = set()
    if wall >= 4 and pos.scores[pos.player] >= 1000 and all(not meld.native.opened for meld in hero.melds):
        reach = set(check_riichi_candidates(uids))
    actions = [Discard(uid, declare) for uid in uids for declare in ((False, True) if uid in reach else (False,))]
    history = pos.history.advance([dict(type="dahai", actor=pos.player, pai=tid_to_mjai(candidate.tile.uid),
                                        tsumogiri=candidate.tile.uid == pos.draw)])
    return TurnView.from_position(replace(pos, history=history, players=players, live_count=wall,
                                          actions=actions, draw=draw, pending_tile=None))


class _Search:
    def __init__(self, model: PlanningModel, config: SearchConfig, objective: str, player: int, explain: bool):
        self.model, self.config, self.objective = model, config, objective
        self.player, self.explain = player, explain
        self.evaluate = OutcomeValue(model.rank, objective, player)
        self.deadline = None if config.budget_ms is None else perf_counter_ns() + int(config.budget_ms * 1e6)
        self.nodes = self.pruned = 0
        self.iterating = False
        self._predictions = {}
        self._ron_scores: dict[tuple[Table, int, bool], list] = {}
        self._safe_scores: dict[tuple, tuple[float, float, dict[str, float]]] = {}
        self._amounts = {}
        self._event_scores = {}
        self._ron_grids = {}

    def run(self, view: TurnView) -> Plan:
        actions, ready = self.order(view, 1)
        depth = 1
        self.iterating = True
        for step in range(2, self.config.depth + 1):
            try:
                updated, _ = self.order(view, step, ordered=[entry.action for entry in actions])
            except BudgetExpired:
                break
            actions, depth = updated, step
        return Plan(actions, depth, self.nodes, self.pruned, ready)

    def order(self, view: TurnView, depth: int, ordered: list[Discard] | None = None):
        pos = view.game
        table = Table.from_position(pos)
        accepted = _accepted(pos)
        if ordered is None:
            ordered = view.actions
        if view not in self._predictions:
            tiles = [view.describe(action).tile for action in view.actions]
            ready, risk = self.model.threat.estimate(pos, tiles)
            leaf = self.model.leaf
            values = events = [None] * len(tiles)
            expand = self.model.roles is not None or self.config.depth > 1
            if leaf is not None:
                x = LeafFeatures(view).matrix(view.actions, ready, full=self.model.roles is not None)
                values = leaf.values(x, self.objective, table.scores[self.player])
                if expand:
                    events = self.forecast(x)
            self._predictions[view] = ready, dict(zip(view.actions, zip(risk, values, events, strict=True), strict=True))
        ready, data = self._predictions[view]
        estimates = []
        best = float("-inf")
        for action in ordered:
            probs, leaf_value, events = data[action]
            self.nodes += 1
            if self.iterating and (self.nodes > self.config.max_nodes or
                                   self.deadline is not None and perf_counter_ns() > self.deadline):
                raise BudgetExpired
            node = self.assess(view, table, accepted, action, tuple(probs), depth, best, leaf_value, events)
            if abs(sum(node.branches.values()) - 1) > 1e-7 or min(node.branches.values()) < -1e-8:
                raise RuntimeError("机会节点概率不守恒")
            if self.objective == "rank" and not -1.500001 <= node.value <= 1.500001:
                raise RuntimeError("顺位效用越界")
            if not node.pruned:
                best = max(best, node.value)
            estimates.append(node)

        def sort_key(entry):
            candidate = view.describe(entry.action)
            return entry.pruned, -entry.value, candidate.distance, -candidate.ukeire, entry.action.riichi, entry.action.uid

        return sorted(estimates, key=sort_key), tuple(map(float, ready))

    def known_amounts(self, pos: Position, winner: int, payer: int | None,
                      tile: Tile | None = None):
        key = id(pos), winner, payer, tile
        if key not in self._amounts:
            model = self.model.payment
            self._amounts[key] = model.distribution(pos, winner, payer, tile)
        return self._amounts[key]

    def learned_ron(self, pos: Position, table: Table, accepted: int, declare: bool,
                    winners: tuple[int, ...], payer: int, tile: Tile | None = None) -> float:
        if len(winners) == 3:
            abort = Payment("abort", -1, True, (0, 0, 0, 0))
            return self.evaluate.many(table, [abort.apply(table, self.player, accepted, False)])[0]
        key = id(pos), accepted, declare, winners, payer
        if key not in self._ron_grids:
            support = [self.model.payment.support(pos, winner, payer) for winner in winners]
            payments = [[win_payment(pos, winner, payer, base) for base in values]
                        for winner, values in zip(winners, support, strict=True)]
            if len(winners) == 1:
                joint = payments[0]
            else:
                joint = [merge_ron(pair) for pair in product(*payments)]
            settled = [payment.apply(table, self.player, accepted, declare) for payment in joint]
            grid = np.asarray(self.evaluate.many(table, settled)).reshape(tuple(map(len, support)))
            self._ron_grids[key] = grid, support
        grid, support = self._ron_grids[key]
        vectors = []
        for winner, values in zip(winners, support, strict=True):
            weights = {base: probability for probability, base in self.known_amounts(pos, winner, payer, tile)}
            vectors.append(np.asarray([weights.get(base, 0.) for base in values]))
        if len(vectors) == 1:
            return float(vectors[0] @ grid)
        return float(vectors[0] @ grid @ vectors[1])

    def result_value(self, pos: Position, table: Table, accepted: int, declare: bool,
                     event: str, mask: int = 0, payer: int = -1) -> float:
        key = id(pos), accepted, declare, event, mask, payer
        if key in self._event_scores:
            return self._event_scores[key]
        if event == "abort":
            rows = [(1., Payment("abort", -1, True, (0, 0, 0, 0)))]
        elif event == "draw":
            rows = [(1., draw_payment(mask, (pos.dealer - self.player) % 4))]
        else:
            winners = tuple((self.player + seat) % 4 for seat in range(4) if mask & (1 << seat))
            if payer >= 0:
                return self.learned_ron(pos, table, accepted, declare, winners,
                                        (self.player + payer) % 4)
            rows = [(weight, win_payment(pos, winners[0], None, base))
                    for weight, base in self.known_amounts(pos, winners[0], None)]
        outcomes = [payment.apply(table, self.player, accepted, declare) for _, payment in rows]
        result = sum(p * value for (p, _), value in zip(rows, self.evaluate.many(table, outcomes), strict=True))
        self._event_scores[key] = result
        return result

    def forecast(self, rows: np.ndarray):
        chances = self.model.leaf.event.predict(rows)
        if self.model.roles is None:
            return list(zip(chances, [None] * len(rows), strict=True))
        categories = range(1, len(EVENTS) - 1)
        features = [role_features(row, i) for row in rows for i in categories]
        roles = self.model.roles.predict(features).reshape(len(rows), len(categories), len(ROLES))
        return list(zip(chances, roles, strict=True))

    def learned_transition(self, pos: Position, table: Table, accepted: int, declare: bool,
                           transition, leaf_value: float):
        probabilities, forecasts = transition
        continuing = float(probabilities[0])
        score = 0.
        branches = {name: float(p) for name, p in zip(EVENTS[1:], probabilities[1:], strict=True)}
        for i, estimate in enumerate(forecasts, 1):
            if probabilities[i] == 0:
                continue
            name = EVENTS[i]
            allowed = [(float(p), mask, payer) for p, (mask, payer) in zip(estimate, ROLES, strict=True)
                       if p > 0 and role_allowed(name, mask, payer)]
            total = sum(p for p, _, _ in allowed)
            value = (sum(p * self.result_value(pos, table, accepted, declare, name, mask, payer)
                         for p, mask, payer in allowed) / total if total else leaf_value)
            score += probabilities[i] * value
        if probabilities[-1] > 0:
            score += probabilities[-1] * self.result_value(pos, table, accepted, declare, "abort")
        return continuing, float(score), branches

    def _ron_matrix(self, pos: Position, table: Table, accepted: int, declare: bool) -> list:
        key = table, accepted, declare
        if key in self._ron_scores:
            return self._ron_scores[key]
        seats = [(self.player + offset) % 4 for offset in range(1, 4)]
        amount_model = self.model.payment
        options = {seat: (amount_model.distribution(pos, seat, self.player, "ron")
                          if amount_model is not None else
                          self.model.events.ron_amounts(seat == pos.dealer, pos.players[seat].riichi,
                                                       len(pos.indicators)))
                   for seat in seats}
        matrix = []
        for mask in range(1, 8):
            winners = [seat for i, seat in enumerate(seats) if (mask >> i) & 1]
            settlements, weights = [], []
            for samples in product(*(options[seat] for seat in winners)):
                base, bonus, weight = [0] * 4, [0] * 4, 1.0
                for (prob, points), seat in zip(samples, winners, strict=True):
                    rel = (seat - self.player) % 4
                    base[0] -= points
                    base[rel] += points
                    bonus[0] -= 300
                    bonus[rel] += 300
                    weight *= prob
                receiver = (winners[0] - self.player) % 4
                payment = Payment("win", receiver, pos.dealer in winners, tuple(base), tuple(bonus))
                settlements.append(payment.apply(table, self.player, accepted, declare))
                weights.append(weight)
            value = sum(prob * v for prob, v in zip(weights, self.evaluate.many(table, settlements), strict=True))
            matrix.append((tuple(winners), value))
        self._ron_scores[key] = matrix
        return matrix

    def _safe_value(self, table: Table, accepted: int, key: tuple, short: bool, declare: bool):
        cache_key = table, accepted, self.model.events.key(key), short, declare
        if cache_key in self._safe_scores:
            return self._safe_scores[cache_key]
        continuing, safe = self.model.events.safe(key, short, self.config.payment_samples)
        outcomes = [payment.apply(table, self.player, accepted, declare) for _, payment in safe]
        estimated = self.evaluate.many(table, outcomes)
        value = sum(weight * score for (weight, _), score in zip(safe, estimated, strict=True))
        events: Counter = Counter()
        for weight, payment in safe:
            events[payment.event] += weight
        result = continuing, value, dict(events)
        self._safe_scores[cache_key] = result
        return result

    @staticmethod
    def _transition(probabilities, leaf_value):
        """用学习到的互斥事件分布拆分继续搜索和局末叶子估值。"""
        values = np.asarray(probabilities, dtype=np.float64)
        values = np.clip(values, 0, None)
        total = values.sum()
        if total <= 0 or len(values) != len(EVENTS):
            raise RuntimeError("事件模型输出不是有效概率分布")
        values /= total
        continuing = float(values[0])
        terminal = 1.0 - continuing
        branches = {name: float(probability) for name, probability in zip(EVENTS[1:], values[1:])
                    if probability > 0}
        return continuing, terminal * float(leaf_value), branches

    def assess(self, view: TurnView, table: Table, accepted: int, action: Discard, risk: tuple,
               depth: int, incumbent: float, leaf_value, transition) -> ActionEstimate:
        pos = view.game
        hero = self.player
        candidate = view.describe(action)
        p_safe = 1.0
        seats = [seat for seat in range(4) if seat != hero]
        for seat in seats:
            p_safe *= 1 - risk[seat]
        p_ron = 1 - p_safe
        terms = 0.0
        if isinstance(self.model.payment, BasePaymentModel):
            possible = [seat for seat in seats if risk[seat] > 0]
            immediate = [tuple(seat for seat, bit in zip(possible, mask, strict=True) if bit)
                         for mask in product((False, True), repeat=len(possible)) if any(mask)]
        else:
            immediate = [winners for winners, _ in self._ron_matrix(pos, table, accepted, False)]
        for winners in immediate:
            chance = 1.0
            for seat in seats:
                chance *= risk[seat] if seat in winners else 1 - risk[seat]
            if chance:
                if isinstance(self.model.payment, BasePaymentModel):
                    value = self.learned_ron(pos, table, accepted, False, winners, hero, candidate.tile)
                else:
                    value = dict(self._ron_matrix(pos, table, accepted, False))[winners]
                terms += chance * value

        key = context(pos, candidate, action.riichi)
        short = depth > 1 and not action.riichi and pos.live_count > 0
        draws = _draws(pos, candidate, self.config.draw_samples) if short else []
        if self.model.roles is not None:
            continuing, safe_value, events = self.learned_transition(
                pos, table, accepted, action.riichi, transition, leaf_value,
            )
        elif draws and transition is not None and leaf_value is not None:
            continuing, safe_value, events = self._transition(transition[0], leaf_value)
        elif not draws and leaf_value is not None:
            # 追立后不再有主动弃牌。标签以弃牌前为基准，已经包含立直棒。
            continuing, safe_value, events = 0., float(leaf_value), {"safe_leaf": 1.}
        else:
            continuing, safe_value, events = self._safe_value(table, accepted, key, bool(draws), action.riichi)
        terms += p_safe * safe_value
        branches = {event: p_safe * weight for event, weight in events.items()}
        branches["hero_deal_in_immediate"] = p_ron
        remaining = p_safe * continuing
        branches["continue_to_next_discard"] = remaining
        if remaining and not draws:
            terms += remaining * leaf_value
        # 有界剪枝针对已构造好的近似分布。任何还未展开的子状态效用至多为 1.5。
        prune = self.config.bounded_prune and not self.explain and self.objective == "rank"
        for weight, draw in draws if remaining > 0 else ():
            if prune and terms + 1.5 * remaining < incumbent - 1e-12:
                self.pruned += 1
                return ActionEstimate(action, terms + 1.5 * remaining, tuple(map(float, risk)),
                                      float(p_ron), branches, True)
            if self.nodes >= self.config.max_nodes or self.deadline is not None and perf_counter_ns() > self.deadline:
                raise BudgetExpired
            child = _next_view(pos, candidate, draw)
            plan, _ = self.order(child, depth - 1)
            mass = p_safe * continuing * weight
            terms += mass * plan[0].value
            remaining -= mass
        return ActionEstimate(action, float(terms), tuple(map(float, risk)), float(p_ron), branches)


class PlanningDiscard(DiscardPolicy):
    """以有限深度搜索为核心的全动作 ECHO 策略。

    弃牌和追立先处理即时放铳。其他非终局动作从动作后特征预测后续事件，
    与弃牌共用局中价值和局末结算。
    """

    def __init__(self, model: PlanningModel, config: SearchConfig | None = None, objective: str = "rank"):
        self.model, self.config, self.objective = model, config or SearchConfig(), objective
        self.last_plan: Plan | None = None

    def plan(self, view: TurnView, *, explain: bool = False) -> Plan:
        return _Search(self.model, self.config, self.objective, view.player, explain).run(view)

    def _native_value(self, game: Position, action: Action,
                      search: _Search, action_probability: float | None = None) -> float:
        if action.action_type in (ActionType.RON, ActionType.TSUMO, ActionType.KYUSHU_KYUHAI):
            value = self._terminal_value(game, action, search.evaluate)
            return value / 1000 if self.objective == "points" else value
        table = Table.from_position(game)
        if self.model.leaf is not None:
            view = TurnView.from_position(game)
            leaf = LeafFeatures(view)
            row = leaf.matrix([action], self.model.threat.ready(game), full=self.model.roles is not None)
            leaf_value = float(self.model.leaf.values(row, self.objective, table.scores[game.player])[0])
            score = leaf_value
            if self.model.roles is not None:
                accepted = _accepted(game)
                continuing, terminal, _ = search.learned_transition(
                    game, table, accepted, False, search.forecast(row)[0], leaf_value,
                )
                score = terminal + continuing * leaf_value
            if self.objective == "points":
                score /= 1000
        else:
            score = search.evaluate.current(table) + 0.01 * native_action_score(game, action)
        if action_probability is not None:
            score += 0.025 * action_probability
        return float(np.clip(score, -1.5, 1.5) if self.objective == "rank" else score)

    def _terminal_value(self, game: Position, action: Action, evaluate: OutcomeValue) -> float:
        table = Table.from_position(game)
        accepted = _accepted(game)
        if action.action_type == ActionType.KYUSHU_KYUHAI:
            payment = Payment("abort", -1, True, (0, 0, 0, 0))
            return evaluate.many(table, [payment.apply(table, game.player, accepted, False)])[0]

        tsumo = action.action_type == ActionType.TSUMO
        tile = action.tile if action.tile is not None else (
            game.draw if tsumo else game.pending_tile.uid if game.pending_tile is not None else None
        )
        payer = None if tsumo else game.pending_actor
        if tile is None or (not tsumo and payer is None):
            raise RuntimeError("和牌动作缺少和牌张或放铳座位")
        result = visible_win(game, action)
        if not result.is_win:
            raise RuntimeError("引擎允许和牌，但可见信息无法重算和牌")
        dealer = game.player == game.dealer
        minimum = base_from_result(result, tsumo=tsumo, dealer=dealer)
        amounts = ((1., minimum),)
        if isinstance(self.model.payment, BasePaymentModel) and game.players[game.player].riichi and not result.yakuman:
            allowed = {base_points(han, result.fu) for han in range(result.han, 14)} if result.han < 13 else {minimum}
            amounts = self.model.payment.distribution(game, game.player, payer, Tile(tile),
                                                      tuple(allowed), minimum)
        settlements = [win_payment(game, game.player, payer, base).apply(table, game.player, accepted, False)
                       for _, base in amounts]
        return sum(p * value for (p, _), value in zip(amounts, evaluate.many(table, settlements), strict=True))

    def choose_all(self, game: Position, native: list[Action],
                   discards: list[Discard]) -> Discard | Action | None:
        self.last_plan = None
        if len(game.actions) == 1:
            return game.actions[0]
        search = _Search(self.model, self.config, self.objective, game.player, False)
        estimates: list[tuple[float, int, Discard | Action]] = []
        choices = [*discards, *native]
        action_probabilities = {}
        if self.model.action is not None and choices:
            probabilities = np.clip(self.model.action.predict(action_features(game, choices, legacy=True))[:, 1],
                                    1e-8, 1.0)
            log_scores = np.log(probabilities)
            log_scores -= log_scores.max()
            action_probabilities = dict(zip(choices, map(float, log_scores), strict=True))
        if discards:
            view = TurnView.from_position(game)
            self.last_plan = search.run(view)
            values = {entry.action: entry.value for entry in self.last_plan.actions}
            if self.objective == "points":
                values = {action: value / 1000 for action, value in values.items()}
            for action in view.actions:
                value = values[action]
                if action in action_probabilities:
                    value += 0.025 * action_probabilities[action]
                estimates.append((value, 1, action))
        estimates.extend((self._native_value(game, action, search, action_probabilities.get(action)), 0, action)
                         for action in native)
        if not estimates:
            return None
        # 原生动作和弃牌采用同一效用方向。平分时保留弃牌，再按 MJAI 动作顺序稳定选择。
        return max(estimates, key=lambda item: (item[0], item[1], repr(item[2])))[2]

    def choose(self, view: TurnView) -> Discard:
        self.last_plan = self.plan(view)
        return self.last_plan.actions[0].action


def load_planning_factory(checkpoint: str | Path, *, objective: str = "rank",
                          **search_options) -> Callable[[], PlanningDiscard]:
    """加载一次权重，返回为每场对局创建独立策略的工厂。"""
    config = SearchConfig(**search_options)
    return partial(PlanningDiscard, PlanningModel.load(checkpoint), config, objective)


def load_echo_factory(checkpoint: str | Path) -> Callable[[], PlanningDiscard]:
    """加载 ECHO，在合法动作中按一层前瞻和期望最终顺位决策。"""
    return load_planning_factory(checkpoint, depth=1, objective="rank")


def learned_post_riichi(checkpoint, *, depth: int = 1, budget_ms: float | None = 100.,
                        objective: str = "rank"):
    """提供带 Greedy 回退的整场策略，用于通用对战入口。"""
    from opponents.baselines import PostRiichi

    make = load_planning_factory(checkpoint, depth=depth, budget_ms=budget_ms, objective=objective)
    return PostRiichi(make())
