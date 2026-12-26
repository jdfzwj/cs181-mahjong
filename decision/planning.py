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
from riichienv import Action, ActionType, Conditions, HandEvaluator

from riichienv.convert import tid_to_mjai

from simulator.rules.scoring import score_win, waits
from simulator.rules.tiles import RED, Tile
from simulator import Discard, Position
from simulator.position import River

from simulator.settlement import Payment, Table

from .events import context, representative
from .actions import features as action_features, native_action_score
from .leaf import EVENTS, LeafFeatures
from .model import PlanningModel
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
        accepted = sum(1 << ((seat - pos.player) % 4) for seat, who in enumerate(pos.players) if who.riichi)
        if ordered is None:
            ordered = view.actions
        if view not in self._predictions:
            tiles = [view.describe(action).tile for action in view.actions]
            ready, risk = self.model.threat.estimate(pos, tiles)
            leaf = self.model.leaf
            values = events = [None] * len(tiles)
            expand = depth > 1 or (not self.iterating and self.config.depth > 1)
            if leaf is not None:
                x = LeafFeatures(view).matrix(view.actions, ready)
                values = leaf.values(x, self.objective, table.scores[self.player])
                if self.objective in ("rank", "points"):
                    deltas = leaf.points.predict(x)
                    global_values = []
                    for delta in deltas:
                        scores = list(table.scores)
                        scores[self.player] += round(float(delta) * 1000)
                        projected = replace(table, scores=tuple(scores))
                        global_value = self.evaluate.current(projected)
                        global_values.append(global_value * 1000 if self.objective == "points" else global_value)
                    values = 0.8 * values + 0.2 * np.asarray(global_values)
                if expand:
                    events = leaf.event.predict(x)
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
            immediate = self._ron_matrix(pos, table, accepted, action.riichi)
            node = self.assess(view, table, accepted, action, tuple(probs), immediate, depth, best,
                               leaf_value, events)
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
               immediate: list, depth: int, incumbent: float, leaf_value, probabilities) -> ActionEstimate:
        pos = view.game
        hero = self.player
        candidate = view.describe(action)
        p_safe = 1.0
        seats = [seat for seat in range(4) if seat != hero]
        for seat in seats:
            p_safe *= 1 - risk[seat]
        p_ron = 1 - p_safe
        terms = 0.0
        for winners, value in immediate:
            chance = 1.0
            for seat in seats:
                chance *= risk[seat] if seat in winners else 1 - risk[seat]
            terms += chance * value

        key = context(pos, candidate, action.riichi)
        short = depth > 1 and not action.riichi and pos.live_count > 0
        draws = _draws(pos, candidate, self.config.draw_samples) if short else []
        if draws and probabilities is not None and leaf_value is not None:
            continuing, safe_value, events = self._transition(probabilities, leaf_value)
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

    弃牌和追立进入 Expectimax。原生动作使用同一份公开动作特征和训练好的
    全动作先验进行排序，缺少新模型时退回可解释的牌效分数。
    """

    def __init__(self, model: PlanningModel, config: SearchConfig | None = None, objective: str = "rank"):
        self.model, self.config, self.objective = model, config or SearchConfig(), objective
        self.last_plan: Plan | None = None

    def plan(self, view: TurnView, *, explain: bool = False) -> Plan:
        return _Search(self.model, self.config, self.objective, view.player, explain).run(view)

    def _native_value(self, game: Position, action: Action,
                      action_probability: float | None = None) -> float:
        if action.action_type in (ActionType.RON, ActionType.TSUMO, ActionType.KYUSHU_KYUHAI):
            value = self._terminal_value(game, action)
            return value / 1000 if self.objective == "points" else value
        score = native_action_score(game, action)
        table = Table.from_position(game)
        evaluator = OutcomeValue(self.model.rank, self.objective, game.player)
        global_value = evaluator.current(table)
        if self.model.leaf is not None:
            view = TurnView.from_position(game)
            leaf = LeafFeatures(view)
            proxy = action.tile
            if proxy is None and game.pending_tile is not None:
                proxy = game.pending_tile.uid
            if proxy is None and game.players[game.player].hand:
                proxy = game.players[game.player].hand[0].uid
            ready, _ = self.model.threat.estimate(game, [Tile(proxy)])
            chances = tuple(ready[(game.player + offset) % 4] for offset in (1, 2, 3))
            row = np.asarray([[*leaf.row(action), *chances]], dtype=np.float32)
            point_delta = float(self.model.leaf.points.predict(row)[0]) * 1000
            projected_scores = list(table.scores)
            projected_scores[game.player] += round(point_delta)
            projected = replace(table, scores=tuple(projected_scores))
            global_value = evaluator.current(projected)
            leaf_value = float(self.model.leaf.values(
                row, self.objective, table.scores[game.player])[0])
            if self.objective == "points":
                leaf_value /= 1000
            score = 0.8 * leaf_value + 0.2 * global_value
        else:
            score = global_value / 1000 if self.objective == "points" else global_value
        if action_probability is not None:
            score += 0.025 * action_probability
        return float(np.clip(score, -1.5, 1.5) if self.objective == "rank" else score)

    def _terminal_value(self, game: Position, action: Action) -> float:
        table = Table.from_position(game)
        evaluate = OutcomeValue(self.model.rank, self.objective, game.player)
        accepted = sum(1 << ((seat - game.player) % 4)
                       for seat, who in enumerate(game.players) if who.riichi)
        if action.action_type == ActionType.KYUSHU_KYUHAI:
            payment = Payment("abort", -1, True, (0, 0, 0, 0))
            return evaluate.many(table, [payment.apply(table, game.player, accepted, False)])[0]

        tsumo = action.action_type == ActionType.TSUMO
        if self.model.payment is not None:
            payers = [seat for seat in range(4) if seat != game.player] if tsumo else [game.pending_actor]
            if any(seat is None for seat in payers):
                raise RuntimeError("荣和动作缺少最后弃牌者")
            options = [self.model.payment.distribution(game, game.player, seat,
                                                       "tsumo" if tsumo else "ron")
                       for seat in payers]
            outcomes, weights = [], []
            for combination in product(*options):
                base = [0] * 4
                honba = [0] * 4
                weight = 1.0
                for (probability, amount), payer in zip(combination, payers, strict=True):
                    relative = (payer - game.player) % 4
                    base[0] += amount
                    base[relative] -= amount
                    honba[0] += 300
                    honba[relative] -= 100 if tsumo else 300
                    weight *= probability
                payment = Payment("win", 0, game.player == game.dealer, tuple(base), tuple(honba),
                                  winners=1, payer=-1 if tsumo else (payers[0] - game.player) % 4)
                outcomes.append(payment.apply(table, game.player, accepted, False))
                weights.append(weight)
            total = sum(weights)
            values = evaluate.many(table, outcomes)
            return float(sum(weight * value for weight, value in zip(weights, values, strict=True)) / total)

        winner = game.players[game.player]
        tile = action.tile if action.tile is not None else (
            game.draw if tsumo else game.pending_tile.uid if game.pending_tile is not None else None
        )
        if tile is None:
            raise RuntimeError("和牌动作缺少和牌张")
        evaluator = HandEvaluator([item.uid for item in winner.hand] + [tile],
                                  [meld.native for meld in winner.melds])
        result = evaluator.calc(
            tile, [marker.uid for marker in game.indicators],
            Conditions(tsumo=tsumo, riichi=winner.riichi,
                       player_wind=(game.player - game.dealer) % 4,
                       round_wind=game.kyoku // 4),
        )
        if not result.is_win:
            return 1.5
        payments = {}
        if tsumo:
            for payer in range(4):
                if payer == game.player:
                    continue
                points = (result.tsumo_agari_ko if payer != game.dealer
                          else result.tsumo_agari_oya)
                if game.player == game.dealer:
                    points = result.tsumo_agari_ko
                payments[payer] = points
        else:
            payments[game.pending_actor] = result.ron_agari
        base = [0] * 4
        honba = [0] * 4
        for payer, points in payments.items():
            relative = (payer - game.player) % 4
            base[0] += points
            base[relative] -= points
            honba[0] += 300
            honba[relative] -= 100 if tsumo else 300
        payment = Payment("win", 0, game.player == game.dealer, tuple(base), tuple(honba),
                          winners=1, payer=-1 if tsumo else (game.pending_actor - game.player) % 4)
        return evaluate.many(table, [payment.apply(table, game.player, accepted, False)])[0]

    def choose_all(self, game: Position, native: list[Action],
                   discards: list[Discard]) -> Discard | Action | None:
        self.last_plan = None
        estimates: list[tuple[float, int, Discard | Action]] = []
        choices = [*discards, *native]
        action_probabilities = {}
        if self.model.action is not None and choices:
            probabilities = np.clip(self.model.action.predict(action_features(game, choices))[:, 1],
                                    1e-8, 1.0)
            log_scores = np.log(probabilities)
            log_scores -= log_scores.max()
            action_probabilities = dict(zip(choices, map(float, log_scores), strict=True))
        if discards:
            view = TurnView.from_position(game)
            self.last_plan = self.plan(view)
            values = {entry.action: entry.value for entry in self.last_plan.actions}
            if self.objective == "points":
                values = {action: value / 1000 for action, value in values.items()}
            for action in view.actions:
                value = values[action]
                if action in action_probabilities:
                    value += 0.025 * action_probabilities[action]
                estimates.append((value, 1, action))
        estimates.extend((self._native_value(game, action, action_probabilities.get(action)), 0, action)
                         for action in native)
        if not estimates:
            return None
        # 原生动作和弃牌采用同一效用方向。平分时保留弃牌，再按 MJAI 动作顺序稳定选择。
        return max(estimates, key=lambda item: (item[0], item[1], repr(item[2])))[2]

    def choose(self, view: TurnView) -> Discard:
        if self.last_plan is None or self.last_plan.actions[0].action not in view.actions:
            self.last_plan = self.plan(view)
        return self.last_plan.actions[0].action


def load_planning_factory(checkpoint: str | Path, *, objective: str = "rank",
                          **search_options) -> Callable[[], PlanningDiscard]:
    """加载一次权重，返回为每场对局创建独立策略的工厂。"""
    config = SearchConfig(**search_options)
    return partial(PlanningDiscard, PlanningModel.load(checkpoint), config, objective)


def load_echo_factory(checkpoint: str | Path) -> Callable[[], PlanningDiscard]:
    """加载 ECHO，按一层前瞻和期望最终顺位选择弃牌。"""
    return load_planning_factory(checkpoint, depth=1, objective="rank")


def learned_post_riichi(checkpoint, *, depth: int = 1, budget_ms: float | None = 100.,
                        objective: str = "rank"):
    """提供带 Greedy 回退的整场策略，用于通用对战入口。"""
    from opponents.baselines import PostRiichi

    make = load_planning_factory(checkpoint, depth=depth, budget_ms=budget_ms, objective=objective)
    return PostRiichi(make())
