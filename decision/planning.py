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

from .events import ROLES, context, representative, role_allowed, role_features
from .actions import after_call, features as action_features, native_action_score
from .leaf import EVENTS, LeafFeatures
from .model import PlanningModel
from .outcomes import LearnedOutcomes, Result
from .payment import BasePaymentModel, base_from_result, ura_base_points, win_payment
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
    call_lookahead: bool = True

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
    mask = pos.history.accepted
    return ((mask >> pos.player) | (mask << (4 - pos.player))) & 15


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
                                          actions=actions, draw=draw, pending_tile=None, pending_actor=None))


EVENT_ROLES = tuple(
    tuple((index, mask, payer) for index, (mask, payer) in enumerate(ROLES)
          if role_allowed(name, mask, payer))
    for name in EVENTS[1:-1]
)
TERMINAL_ACTIONS = (ActionType.RON, ActionType.TSUMO, ActionType.KYUSHU_KYUHAI)


class _Search:
    def __init__(self, model: PlanningModel, config: SearchConfig, objective: str, player: int, explain: bool,
                 outcomes: LearnedOutcomes | None = None):
        self.model, self.config, self.objective = model, config, objective
        self.player, self.explain = player, explain
        self.outcomes = outcomes
        self.evaluate = outcomes.evaluate if outcomes is not None else OutcomeValue(model.rank, objective, player)
        self.deadline = None if config.budget_ms is None else perf_counter_ns() + int(config.budget_ms * 1e6)
        self.nodes = self.pruned = 0
        self.iterating = False
        self._predictions = {}
        self._ron_scores: dict[tuple[Table, int, bool], list] = {}
        self._safe_scores: dict[tuple, tuple[float, float, dict[str, float]]] = {}

    def run(self, view: TurnView) -> Plan:
        self.iterating = False
        actions, ready = self.order(view, 1)
        depth = 1
        self.iterating = True
        for step in range(2, self.config.depth + 1):
            try:
                updated, _ = self.order(view, step, ordered=[entry.action for entry in actions])
            except BudgetExpired:
                break
            actions, depth = updated, step
        self.iterating = False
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
            learned = (self.learned_scores(pos, view.actions, values, events, risk, tiles)
                       if self.outcomes is not None else [None] * len(tiles))
            predictions = zip(risk, values, events, learned, strict=True)
            self._predictions[view] = ready, dict(zip(view.actions, predictions, strict=True))
        ready, data = self._predictions[view]
        estimates = []
        best = float("-inf")
        for action in ordered:
            probs, leaf_value, events, learned = data[action]
            self.nodes += 1
            if self.iterating and (self.nodes > self.config.max_nodes or
                                   self.deadline is not None and perf_counter_ns() > self.deadline):
                raise BudgetExpired
            node = self.assess(view, table, accepted, action, tuple(probs), depth, best, leaf_value, events, learned)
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

    def forecast(self, rows: np.ndarray):
        chances = self.model.leaf.event.predict(rows)
        if self.model.roles is None:
            return list(zip(chances, [None] * len(rows), strict=True))
        categories = range(1, len(EVENTS) - 1)
        features = [role_features(row, i) for row in rows for i in categories]
        roles = self.model.roles.predict(features).reshape(len(rows), len(categories), len(ROLES))
        return list(zip(chances, roles, strict=True))

    def learned_scores(self, pos, actions, leaves, forecasts, risks=None, tiles=None):
        """收集整组候选的结算请求，再计算各动作的期望效用。"""
        immediate, terminal = [], []
        relative_seats = [(pos.player + offset) % 4 for offset in (1, 2, 3)]
        for i, (action, forecast, leaf) in enumerate(zip(actions, forecasts, leaves, strict=True)):
            probabilities, roles = forecast
            now = []
            if risks is not None:
                risks_by_seat = risks[i, relative_seats]
                for mask in range(1, 8):
                    chance = 1.
                    for seat, risk in enumerate(risks_by_seat):
                        chance *= risk if mask & (1 << seat) else 1 - risk
                    if chance:
                        result = Result("abort") if mask == 7 else Result("win", mask << 1, 0)
                        now.append((chance, (result, None if mask == 7 else tiles[i])))
            immediate.append(now)

            declare = isinstance(action, Discard) and action.riichi
            later, fallback = [], 0.
            for name, weight, valid, estimate in zip(EVENTS[1:-1], probabilities[1:-1],
                                                     EVENT_ROLES, roles, strict=True):
                if not weight:
                    continue
                entries = [(float(estimate[index]), mask, payer) for index, mask, payer in valid
                           if estimate[index] > 0]
                total = sum(p for p, _, _ in entries)
                if total:
                    kind = "draw" if name == "draw" else "win"
                    later.extend((weight * p / total, (Result(kind, mask, payer, declare), None))
                                 for p, mask, payer in entries)
                else:
                    fallback += weight * leaf
            if probabilities[-1]:
                later.append((probabilities[-1], (Result("abort", declare=declare), None)))
            terminal.append((later, fallback))

        requests = [result for group in immediate for _, result in group]
        requests.extend(result for rows, _ in terminal for _, result in rows)
        outcomes = self.outcomes.values(pos, Table.from_position(pos), _accepted(pos), requests)
        estimates = []
        for now, (later, fallback), (probabilities, _) in zip(immediate, terminal, forecasts, strict=True):
            scores = {name: float(p) for name, p in zip(EVENTS[1:], probabilities[1:], strict=True)}
            estimates.append((sum(p * outcomes[result] for p, result in now),
                              float(probabilities[0]),
                              float(fallback + sum(p * outcomes[result] for p, result in later)), scores))
        return estimates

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
               depth: int, incumbent: float, leaf_value, transition, learned) -> ActionEstimate:
        pos = view.game
        hero = self.player
        candidate = view.describe(action)
        seats = [seat for seat in range(4) if seat != hero]
        p_safe = (1 - risk[seats[0]]) * (1 - risk[seats[1]]) * (1 - risk[seats[2]])
        p_ron = 1 - p_safe
        short = depth > 1 and not action.riichi and pos.live_count > 0
        draws = _draws(pos, candidate, self.config.draw_samples) if short else []
        if learned is not None:
            terms, continuing, safe_value, events = learned
        else:
            terms = 0.
            for winners, value in self._ron_matrix(pos, table, accepted, False):
                chance = 1.
                for seat in seats:
                    chance *= risk[seat] if seat in winners else 1 - risk[seat]
                terms += chance * value
            if draws and transition is not None and leaf_value is not None:
                continuing, safe_value, events = self._transition(transition[0], leaf_value)
            elif not draws and leaf_value is not None:
                # 追立后不再有主动弃牌。标签以弃牌前为基准，已经包含立直棒。
                continuing, safe_value, events = 0., float(leaf_value), {"safe_leaf": 1.}
            else:
                key = context(pos, candidate, action.riichi)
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

    弃牌和追立先处理即时放铳。吃碰比较成立后的合法弃牌。
    其他非终局动作从动作后特征预测后续事件。
    """

    def __init__(self, model: PlanningModel, config: SearchConfig | None = None, objective: str = "rank"):
        self.model, self.config, self.objective = model, config or SearchConfig(), objective
        self.last_plan: Plan | None = None
        self._table: tuple[int, Table] | None = None
        self._outcomes: LearnedOutcomes | None = None

    def _search(self, game: Position, *, explain: bool = False) -> _Search:
        if isinstance(self.model.payment, BasePaymentModel):
            key = game.player, Table.from_position(game)
            if key != self._table:
                value = OutcomeValue(self.model.rank, self.objective, game.player)
                self._outcomes = LearnedOutcomes(self.model.payment, value)
                self._table = key
        return _Search(self.model, self.config, self.objective, game.player, explain, self._outcomes)

    def plan(self, view: TurnView, *, explain: bool = False) -> Plan:
        return self._search(view.game, explain=explain).run(view)

    def _native_values(self, game: Position, actions: list[Action], search: _Search) -> dict[Action, float]:
        estimates = {}
        learned = []
        for action in actions:
            kind = action.action_type
            if kind in TERMINAL_ACTIONS:
                estimates[action] = self._terminal_value(game, action, search.evaluate)
            elif self.config.call_lookahead and search.outcomes is not None and kind in (ActionType.CHI, ActionType.PON):
                called = TurnView.from_position(after_call(game, action))
                # 副露和必选的随手弃牌属于同一次前瞻，不经过对手摸牌。
                estimates[action] = search.run(called).actions[0].value
            else:
                learned.append(action)
        if not learned:
            return estimates

        table = Table.from_position(game)
        if self.model.leaf is None:
            base = search.evaluate.current(table)
            scale = 10 if self.objective == "points" else 0.01
            estimates.update({action: base + scale * native_action_score(game, action)
                              for action in learned})
        else:
            view = TurnView.from_position(game)
            leaf = LeafFeatures(view)
            rows = leaf.matrix(learned, self.model.threat.ready(game), full=search.outcomes is not None)
            values = self.model.leaf.values(rows, self.objective, table.scores[game.player])
            if search.outcomes is not None:
                transitions = search.learned_scores(game, learned, values, search.forecast(rows))
                values = [terminal + continuing * value
                          for value, (_, continuing, terminal, _) in zip(values, transitions, strict=True)]
            estimates.update(zip(learned, map(float, values), strict=True))
        return estimates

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
            allowed = ura_base_points(game, Tile(tile), result, tsumo=tsumo)
            amounts = self.model.payment.distribution(game, game.player, payer, Tile(tile),
                                                      allowed, minimum)
        settlements = [win_payment(game, game.player, payer, base).apply(table, game.player, accepted, False)
                       for _, base in amounts]
        return sum(p * value for (p, _), value in zip(amounts, evaluate.many(table, settlements), strict=True))

    def choose_all(self, game: Position, native: list[Action],
                   discards: list[Discard]) -> Discard | Action | None:
        self.last_plan = None
        if len(game.actions) == 1:
            return game.actions[0]
        search = self._search(game)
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
            view = TurnView.from_position(game, collapse_equivalent=False)
            self.last_plan = search.run(view)
            for entry in self.last_plan.actions:
                if entry.pruned:
                    continue
                action = entry.action
                value = entry.value / 1000 if self.objective == "points" else entry.value
                if action in action_probabilities:
                    value += 0.025 * action_probabilities[action]
                estimates.append((value, 1, action))
        if native:
            values = self._native_values(game, native, search)
            for action in native:
                value = values[action] / 1000 if self.objective == "points" else values[action]
                if action.action_type not in TERMINAL_ACTIONS:
                    value += 0.025 * action_probabilities.get(action, 0.)
                estimates.append((float(np.clip(value, -1.5, 1.5)) if self.objective == "rank" else value, 0, action))
        if not estimates:
            return None
        # 同效用时保留弃牌，弃牌之间沿用搜索的牌效排序。
        return max(estimates, key=lambda item: (item[0], item[1]))[2]

    def choose(self, view: TurnView) -> Discard:
        self.last_plan = self.plan(view)
        return self.last_plan.actions[0].action


def load_planning_factory(checkpoint: str | Path, *, objective: str = "rank",
                          **search_options) -> Callable[[], PlanningDiscard]:
    """加载一次权重，返回为每场对局创建独立策略的工厂。"""
    config = SearchConfig(**search_options)
    return partial(PlanningDiscard, PlanningModel.load(checkpoint), config, objective)


def load_echo_factory(checkpoint: str | Path, *, depth: int = 1, **search_options) -> Callable[[], PlanningDiscard]:
    """加载按期望最终顺位决策的 ECHO，默认使用一层前瞻。"""
    return load_planning_factory(checkpoint, depth=depth, objective="rank", **search_options)


def learned_post_riichi(checkpoint, *, depth: int = 1, budget_ms: float | None = 100.,
                        objective: str = "rank"):
    """提供带 Greedy 回退的整场策略，用于通用对战入口。"""
    from opponents.baselines import PostRiichi

    make = load_planning_factory(checkpoint, depth=depth, budget_ms=budget_ms, objective=objective)
    return PostRiichi(make())
