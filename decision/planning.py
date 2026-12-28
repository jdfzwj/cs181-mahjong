"""单步 Expectimax。比较本家合法弃牌及原生动作，估计四人结算和后续局面价值。

每个机会节点先处理当前弃牌的荣和，再使用监督学习得到的条件事件和支付模型。
继续分支由局中价值函数压缩，局末分支通过规则结算后调用半庄价值函数。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from riichienv import Action, ActionType

from simulator.rules.scoring import visible_win
from simulator.rules.tiles import Tile
from simulator import Discard, Position

from simulator.settlement import Payment, Table

from .events import (CALL_ACTIONS, ROLES, context, representative, response_features,
                     response_value_features, role_allowed, role_features)
from .actions import after_call, features as action_features, native_action_score
from .leaf import EVENTS, LeafFeatures
from .model import PlanningModel
from .outcomes import LearnedOutcomes, Result
from .payment import BasePaymentModel, base_from_result, ura_base_points, win_payment
from .policy import DiscardPolicy
from .state import TurnView
from .value import OutcomeValue


@dataclass(frozen=True)
class SearchConfig:
    payment_samples: int = 16
    call_lookahead: bool = True
    point_weight: float = 0.0
    use_blocked_call_value: bool = True
    use_risk_calibration: bool = True

    def __post_init__(self):
        if self.payment_samples < 1:
            raise ValueError("支付分支采样数必须为正")
        if not np.isfinite(self.point_weight) or self.point_weight < 0:
            raise ValueError("点数权重须为有限非负数")


@dataclass
class ActionEstimate:
    action: Discard
    value: float
    by_seat: tuple[float, ...]
    deal_in: float
    branches: dict[str, float]
    points_value: float | None = None


@dataclass
class Plan:
    actions: list[ActionEstimate]
    nodes: int
    p_tenpai: tuple[float, ...]


def _relative_mask(pos: Position, mask: int) -> int:
    return ((mask >> pos.player) | (mask << (4 - pos.player))) & 15


def _accepted(pos: Position) -> int:
    return _relative_mask(pos, pos.history.accepted)


EVENT_ROLES = tuple(
    tuple((index, mask, payer) for index, (mask, payer) in enumerate(ROLES)
          if role_allowed(name, mask, payer))
    for name in EVENTS[1:-1]
)
TERMINAL_ACTIONS = (ActionType.RON, ActionType.TSUMO, ActionType.KYUSHU_KYUHAI)
POINT_WEIGHT_DECAY = 0.75
CONTINUE, HERO_WIN, _, _, _, DRAW, ABORT = range(len(EVENTS))


class _Search:
    def __init__(self, model: PlanningModel, config: SearchConfig, objective: str, player: int, explain: bool,
                 outcomes: LearnedOutcomes | None = None):
        self.model, self.config, self.objective = model, config, objective
        self.player, self.explain = player, explain
        self.outcomes = outcomes
        self.evaluate = outcomes.evaluate if outcomes is not None else OutcomeValue(model.rank, objective, player)
        self.outcomes_points = None
        self.evaluate_points = None
        if outcomes is not None and objective == "rank" and config.point_weight:
            self.evaluate_points = OutcomeValue(model.rank, "points", player)
            self.outcomes_points = LearnedOutcomes(outcomes.model, self.evaluate_points)
        self.nodes = 0
        self._predictions = {}
        self._ron_scores: dict[tuple[Table, int, bool], list] = {}
        self._safe_scores: dict[tuple, tuple[float, float, dict[str, float]]] = {}

    def run(self, view: TurnView) -> Plan:
        actions, ready = self.order(view)
        return Plan(actions, self.nodes, ready)

    def order(self, view: TurnView, ordered: list[Discard] | None = None):
        pos = view.game
        table = Table.from_position(pos)
        accepted = _accepted(pos)
        if ordered is None:
            ordered = view.actions
        if view not in self._predictions:
            tiles = [view.describe(action).tile for action in view.actions]
            ready, risk = self.model.threat.estimate(
                pos, tiles, use_calibration=self.config.use_risk_calibration,
            )
            leaf = self.model.leaf
            values = point_values = events = [None] * len(tiles)
            expand = self.model.roles is not None
            if leaf is not None:
                x = LeafFeatures(view).matrix(
                    view.actions, ready, full=self.model.roles is not None,
                    extended=leaf.extended, corrected=leaf.corrected,
                )
                values = leaf.values(x, self.objective, table.scores[self.player])
                if self.outcomes_points is not None:
                    point_values = leaf.values(x, "points", table.scores[self.player])
                if expand:
                    events = self.forecast(pos, view.actions, x)
            learned = (self.learned_scores(pos, view.actions, values, events, risk, tiles, point_values)
                       if self.outcomes is not None else [None] * len(tiles))
            predictions = zip(risk, values, point_values, events, learned, strict=True)
            self._predictions[view] = ready, dict(zip(view.actions, predictions, strict=True))
        ready, data = self._predictions[view]
        estimates = []
        for action in ordered:
            probs, leaf_value, point_leaf, events, learned = data[action]
            self.nodes += 1
            node = self.assess(view, table, accepted, action, tuple(probs), leaf_value,
                               point_leaf, events, learned)
            if abs(sum(node.branches.values()) - 1) > 1e-7 or min(node.branches.values()) < -1e-8:
                raise RuntimeError("机会节点概率不守恒")
            if self.objective == "rank" and not -1.500001 <= node.value <= 1.500001:
                raise RuntimeError("顺位效用越界")
            estimates.append(node)

        def sort_key(entry):
            candidate = view.describe(entry.action)
            return -entry.value, candidate.distance, -candidate.ukeire, entry.action.riichi, entry.action.uid

        return sorted(estimates, key=sort_key), tuple(map(float, ready))

    def forecast(self, pos: Position, actions, rows: np.ndarray):
        chances = self.model.leaf.event.predict(rows)
        if self.model.roles is None:
            return list(zip(chances, [None] * len(rows), [None] * len(rows), strict=True))
        deposits = [None] * len(rows)
        if self.model.leaf.corrected:
            chances[:, HERO_WIN] = 0
            chances /= chances.sum(axis=1, keepdims=True)
            deposits = self.model.reach.predict(rows)
            for action, chance in zip(actions, chances, strict=True):
                final_discard = isinstance(action, Discard) or (
                    action.action_type == ActionType.PASS and pos.history.pending_discard is not None)
                pending = _accepted(pos) | _relative_mask(pos, pos.history.pending_reach)
                if isinstance(action, Discard) and action.riichi:
                    pending |= 1
                if final_discard and (pos.live_count <= 0 or pending == 15):
                    chance[:] = 0
                    chance[ABORT if pending == 15 else DRAW] = 1
        categories = range(1, len(EVENTS) - 1)
        features = [role_features(row, i) for row in rows for i in categories]
        roles = self.model.roles.predict(features).reshape(len(rows), len(categories), len(ROLES))
        return list(zip(chances, roles, deposits, strict=True))

    def _deposit_options(self, pos, action, predictions):
        if predictions is None:
            return ((0, 1.0),)
        fixed = _relative_mask(pos, pos.history.pending_reach)
        forbidden = _accepted(pos) | 1
        final = pos.live_count <= 0
        if final:
            return ((fixed, 1.0),)
        probabilities = Counter()
        for mask, probability in enumerate(predictions):
            if probability:
                probabilities[(mask & ~forbidden) | fixed] += float(probability)
        options = probabilities.most_common(2)
        if len(options) == 2 and options[1][1] < 0.05:
            options = options[:1]
        total = sum(probability for _, probability in options)
        return tuple((mask, probability / total) for mask, probability in options)

    def _learned_inputs(self, pos, actions, forecasts, risks, tiles):
        """构造一次机会节点的共享分支，避免顺位和点数目标重复建树。"""
        immediate, terminal = [], []
        relative_seats = [(pos.player + offset) % 4 for offset in (1, 2, 3)]
        for i, (action, forecast) in enumerate(zip(actions, forecasts, strict=True)):
            probabilities, roles, deposits = forecast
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
            reaches = self._deposit_options(pos, action, deposits)
            later, fallback = [], 0.
            for name, weight, valid, estimate in zip(EVENTS[1:-1], probabilities[1:-1],
                                                     EVENT_ROLES, roles, strict=True):
                if not weight:
                    continue
                for reach_mask, reach_probability in reaches:
                    required = (_accepted(pos) | reach_mask | int(declare)) if deposits is not None else 0
                    entries = [(float(estimate[index]), mask, payer) for index, mask, payer in valid
                               if name != "draw" or mask & required == required]
                    total = sum(p for p, _, _ in entries)
                    mass = weight * reach_probability
                    if total:
                        kind = "draw" if name == "draw" else "win"
                        later.extend((mass * p / total, (Result(kind, mask, payer, declare, reach_mask), None))
                                     for p, mask, payer in entries if p)
                    elif name == "draw" and deposits is not None:
                        later.append((mass, (Result("draw", required, declare=declare, reaches=reach_mask), None)))
                    else:
                        fallback += mass
            later.extend((probabilities[ABORT] * chance, (Result("abort", declare=declare, reaches=mask), None))
                         for mask, chance in reaches if probabilities[ABORT])
            terminal.append((later, fallback))

        requests = [result for group in immediate for _, result in group]
        requests.extend(result for rows, _ in terminal for _, result in rows)
        return immediate, terminal, requests

    @staticmethod
    def _assemble_scores(immediate, terminal, forecasts, leaves, values):
        estimates = []
        for index, (now, (later, fallback), (probabilities, _, _)) in enumerate(
                zip(immediate, terminal, forecasts, strict=True)):
            scores = {name: float(p) for name, p in zip(EVENTS[1:], probabilities[1:], strict=True)}
            estimates.append((sum(p * values[result] for p, result in now),
                              float(probabilities[CONTINUE]),
                              float(fallback * leaves[index] +
                                    sum(p * values[result] for p, result in later)), scores))
        return estimates

    def learned_scores(self, pos, actions, leaves, forecasts, risks=None, tiles=None, point_leaves=None):
        """收集整组候选的结算请求，再计算顺位和点数期望效用。"""
        immediate, terminal, requests = self._learned_inputs(pos, actions, forecasts, risks, tiles)
        table = Table.from_position(pos)
        if self.outcomes_points is None or point_leaves is None:
            values = self.outcomes.values(pos, table, _accepted(pos), requests)
            return self._assemble_scores(immediate, terminal, forecasts, leaves, values)
        rank_values, point_values = self.outcomes.values_multi(
            pos, table, _accepted(pos), requests,
            (self.outcomes.evaluate, self.evaluate_points),
        )
        rank = self._assemble_scores(immediate, terminal, forecasts, leaves, rank_values)
        points = self._assemble_scores(immediate, terminal, forecasts, point_leaves, point_values)
        return list(zip(rank, points, strict=True))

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

    def _safe_value(self, table: Table, accepted: int, key: tuple, declare: bool):
        cache_key = table, accepted, self.model.events.key(key), False, declare
        if cache_key in self._safe_scores:
            return self._safe_scores[cache_key]
        continuing, safe = self.model.events.safe(key, False, self.config.payment_samples)
        outcomes = [payment.apply(table, self.player, accepted, declare) for _, payment in safe]
        estimated = self.evaluate.many(table, outcomes)
        value = sum(weight * score for (weight, _), score in zip(safe, estimated, strict=True))
        events: Counter = Counter()
        for weight, payment in safe:
            events[payment.event] += weight
        result = continuing, value, dict(events)
        self._safe_scores[cache_key] = result
        return result

    def assess(self, view: TurnView, table: Table, accepted: int, action: Discard, risk: tuple,
               leaf_value, point_leaf, transition, learned) -> ActionEstimate:
        pos = view.game
        hero = self.player
        candidate = view.describe(action)
        seats = [seat for seat in range(4) if seat != hero]
        p_safe = (1 - risk[seats[0]]) * (1 - risk[seats[1]]) * (1 - risk[seats[2]])
        p_ron = 1 - p_safe
        point_value = None
        if learned is not None:
            if self.outcomes_points is not None:
                learned, point_learned = learned
            else:
                point_learned = None
            terms, continuing, safe_value, events = learned
            if point_learned is not None:
                point_terms, point_continuing, point_safe_value, _ = point_learned
                point_terms += p_safe * point_safe_value
                point_remaining = p_safe * point_continuing
                if point_remaining and point_leaf is not None:
                    point_terms += point_remaining * point_leaf
                point_value = float(point_terms)
        else:
            terms = 0.
            for winners, value in self._ron_matrix(pos, table, accepted, False):
                chance = 1.
                for seat in seats:
                    chance *= risk[seat] if seat in winners else 1 - risk[seat]
                terms += chance * value
            if leaf_value is not None:
                # 追立后不再有主动弃牌。标签以弃牌前为基准，已经包含立直棒。
                continuing, safe_value, events = 0., float(leaf_value), {"safe_leaf": 1.}
            else:
                key = context(pos, candidate, action.riichi)
                continuing, safe_value, events = self._safe_value(table, accepted, key, action.riichi)
        terms += p_safe * safe_value
        branches = {event: p_safe * weight for event, weight in events.items()}
        branches["hero_deal_in_immediate"] = p_ron
        remaining = p_safe * continuing
        branches["continue_to_leaf"] = remaining
        if remaining and leaf_value is not None:
            terms += remaining * leaf_value
        return ActionEstimate(action, float(terms), tuple(map(float, risk)), float(p_ron), branches,
                              point_value)


class PlanningDiscard(DiscardPolicy):
    """以单步机会期望为核心的全动作 ECHO 策略。

    弃牌和追立先处理即时放铳。吃碰比较成立后的合法弃牌。
    其他非终局动作从动作后特征预测后续事件。
    """

    def __init__(self, model: PlanningModel, config: SearchConfig | None = None, objective: str = "rank"):
        self.model, self.config, self.objective = model, config or SearchConfig(), objective
        self.last_plan: Plan | None = None
        self.last_action_scores: dict[Choice, float] = {}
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

    def _point_weight(self, game: Position) -> float:
        if self.objective != "rank":
            return 0.0
        return self.config.point_weight * POINT_WEIGHT_DECAY ** min(game.kyoku, 8)

    def _combined_value(self, game: Position, rank: float, points: float | None) -> float:
        return float(rank if points is None else rank + self._point_weight(game) * points)

    def _native_values(self, game: Position, actions: list[Action], search: _Search
                       ) -> dict[Action, tuple[float, float | None]]:
        estimates = {}
        learned = []
        for action in actions:
            kind = action.action_type
            if kind == ActionType.RON and self.model.response is not None:
                # 同一窗口的其他荣和会改变本家和牌后的结算。
                continue
            if kind in TERMINAL_ACTIONS:
                estimates[action] = self._terminal_values(game, action, search)
            elif (self.config.call_lookahead or self.model.response is not None) and search.outcomes is not None and kind in (ActionType.CHI, ActionType.PON):
                called = TurnView.from_position(after_call(game, action))
                # 副露和必选的随手弃牌属于同一次前瞻，不经过对手摸牌。
                plan = search.run(called)
                entry = max(plan.actions, key=lambda row: self._combined_value(
                    called.game, row.value, row.points_value,
                ))
                estimates[action] = entry.value, entry.points_value
            else:
                learned.append(action)
        if not learned:
            return estimates

        table = Table.from_position(game)
        if self.model.leaf is None:
            base = search.evaluate.current(table)
            scale = 10 if self.objective == "points" else 0.01
            estimates.update({action: (base + scale * native_action_score(game, action), None)
                              for action in learned})
        else:
            view = TurnView.from_position(game)
            leaf = LeafFeatures(view)
            rows = leaf.matrix(
                learned, self.model.threat.ready(game), full=search.outcomes is not None,
                extended=self.model.leaf.extended, corrected=self.model.leaf.corrected,
            )
            values = self.model.leaf.values(rows, self.objective, table.scores[game.player])
            point_values = (
                self.model.leaf.values(rows, "points", table.scores[game.player])
                if search.outcomes_points is not None else [None] * len(learned)
            )
            if search.outcomes is not None:
                transitions = search.learned_scores(
                    game, learned, values, search.forecast(game, learned, rows), point_leaves=point_values,
                )
                if search.outcomes_points is not None:
                    rank_values, expected_points = [], []
                    for rank_leaf, point_leaf, transition in zip(values, point_values, transitions, strict=True):
                        rank_transition, point_transition = transition
                        _, continuing, terminal, _ = rank_transition
                        _, point_continuing, point_terminal, _ = point_transition
                        rank_values.append(terminal + continuing * rank_leaf)
                        expected_points.append(point_terminal + point_continuing * point_leaf)
                    values, point_values = rank_values, expected_points
                else:
                    values = [terminal + continuing * value
                              for value, (_, continuing, terminal, _) in zip(values, transitions, strict=True)]
            estimates.update({action: (float(rank), None if points is None else float(points))
                              for action, rank, points in zip(learned, values, point_values, strict=True)})
        if self.model.response is not None and game.pending_actor is not None and game.pending_tile is not None:
            self._resolve_responses(game, actions, search, estimates)
        return estimates

    def _resolve_responses(self, game, actions, search, estimates):
        """同一张待响应牌先结算他家荣和，再考虑鸣牌优先级。"""
        skipped = next((action for action in actions if action.action_type == ActionType.PASS), None)
        if skipped is None:
            return
        calls = [action for action in actions if action.action_type in CALL_ACTIONS]
        if calls:
            probabilities = self.model.response.predict([response_features(game, action) for action in calls])
            for action, chance in zip(calls, probabilities[:, 1], strict=True):
                success_rank, success_points = estimates[action]
                if self.config.use_blocked_call_value and self.model.response_value is not None:
                    blocked_rank = float(np.clip(self.model.response_value.predict(
                        [response_value_features(game, action)]
                    )[0], -1.5, 1.5))
                else:
                    blocked_rank = estimates[skipped][0]
                blocked_points = estimates[skipped][1]
                mixed_points = (None if success_points is None or blocked_points is None else
                                (1 - chance) * success_points + chance * blocked_points)
                estimates[action] = ((1 - chance) * success_rank + chance * blocked_rank, mixed_points)
        tile = game.pending_tile
        source = game.pending_actor
        _, risk = self.model.threat.estimate(
            game, [tile], use_calibration=self.config.use_risk_calibration,
        )
        distribution = {0: 1.0}
        for seat in range(4):
            if seat in (game.player, source):
                continue
            p = risk[0, seat]
            bit = 1 << ((seat - game.player) % 4)
            distribution = {mask: weight for current, probability in distribution.items()
                            for mask, weight in ((current, probability * (1 - p)), (current | bit, probability * p))
                            if weight}
        payer = (source - game.player) % 4
        branches = {(Result("win", mask, payer), tile): chance
                    for mask, chance in distribution.items() if mask}
        ron = next((action for action in actions if action.action_type == ActionType.RON), None)
        if not branches and ron is None:
            return
        evaluators = (search.evaluate,) if search.evaluate_points is None else (search.evaluate, search.evaluate_points)
        claims, visible = {}, None
        if ron is not None:
            _, _, visible = self._visible_payment(game, ron)
            for mask, chance in distribution.items():
                result = Result("abort") if mask.bit_count() == 2 else Result("win", mask | 1, payer)
                claims[result, tile] = chance
        values = search.outcomes.values_multi(game, Table.from_position(game), _accepted(game),
                                              (*branches, *claims), evaluators, visible_ron=visible)
        now = tuple(sum(chance * row[key] for key, chance in branches.items()) for row in values)
        survive = distribution.get(0, 0.)
        for action in [skipped, *calls]:
            estimates[action] = tuple(
                value + survive * estimates[action][i] for i, value in enumerate(now)
            ) + ((None,) if len(now) == 1 else ())
        if ron is not None:
            scores = tuple(sum(chance * row[key] for key, chance in claims.items()) for row in values)
            estimates[ron] = scores if len(scores) == 2 else (scores[0], None)

    def _terminal_values(self, game: Position, action: Action, search: _Search) -> tuple[float, float | None]:
        rank = self._terminal_value(game, action, search.evaluate)
        points = (self._terminal_value(game, action, search.evaluate_points)
                  if search.evaluate_points is not None else None)
        return rank, points

    def _terminal_value(self, game: Position, action: Action, evaluate: OutcomeValue) -> float:
        table = Table.from_position(game)
        accepted = _accepted(game)
        if action.action_type == ActionType.KYUSHU_KYUHAI:
            payment = Payment("abort", -1, True, (0, 0, 0, 0))
            return evaluate.many(table, [payment.apply(table, game.player, accepted, False)])[0]

        _, payer, amounts = self._visible_payment(game, action)
        settlements = [win_payment(game, game.player, payer, base).apply(table, game.player, accepted, False)
                       for _, base in amounts]
        return sum(p * value for (p, _), value in zip(amounts, evaluate.many(table, settlements), strict=True))

    def _visible_payment(self, game: Position, action: Action):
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
        return tile, payer, amounts

    def choose_all(self, game: Position, native: list[Action],
                   discards: list[Discard]) -> Discard | Action | None:
        self.last_plan = None
        self.last_action_scores = {}
        if len(game.actions) == 1:
            return game.actions[0]
        estimates = self.score_actions(game, native, discards)
        self.last_action_scores = {action: float(value) for value, _, action in estimates}
        return max(estimates, key=lambda item: (item[0], item[1]))[2] if estimates else None

    def score_actions(self, game: Position, native: list[Action], discards: list[Discard], *,
                      explain: bool = False) -> list[tuple[float, int, Discard | Action]]:
        self.last_plan = None
        search = self._search(game, explain=explain)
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
                action = entry.action
                value = (entry.value / 1000 if self.objective == "points" else
                         self._combined_value(game, entry.value, entry.points_value))
                if action in action_probabilities:
                    value += 0.025 * action_probabilities[action]
                estimates.append((value, 1, action))
        if native:
            values = self._native_values(game, native, search)
            for action in native:
                rank_value, points_value = values[action]
                value = (rank_value / 1000 if self.objective == "points" else
                         self._combined_value(game, rank_value, points_value))
                if action.action_type not in TERMINAL_ACTIONS:
                    value += 0.025 * action_probabilities.get(action, 0.)
                estimates.append((float(value), 0, action))
        return estimates

    def choose(self, view: TurnView) -> Discard:
        self.last_plan = self.plan(view)
        entry = max(self.last_plan.actions,
                    key=lambda row: self._combined_value(view.game, row.value, row.points_value))
        return entry.action


def load_planning_factory(checkpoint: str | Path, *, objective: str = "rank",
                          **search_options) -> Callable[[], PlanningDiscard]:
    """加载一次权重，返回为每场对局创建独立策略的工厂。"""
    config = SearchConfig(**search_options)
    return partial(PlanningDiscard, PlanningModel.load(checkpoint), config, objective)


def load_echo_factory(checkpoint: str | Path, **search_options) -> Callable[[], PlanningDiscard]:
    """加载按期望最终顺位进行单步决策的 ECHO。"""
    return load_planning_factory(checkpoint, objective="rank", **search_options)


def learned_post_riichi(checkpoint, *, objective: str = "rank", **search_options):
    """提供带 Greedy 回退的整场策略，用于通用对战入口。"""
    from opponents.baselines import PostRiichi

    make = load_planning_factory(checkpoint, objective=objective, **search_options)
    return PostRiichi(make())
