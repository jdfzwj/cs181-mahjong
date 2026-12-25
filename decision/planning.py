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
        self._event_scores = {}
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
        options = {seat: (amount_model.distribution(pos, seat)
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

    def _transition(self, table, accepted, key, probabilities):
        # 分类器给出互斥事件的总概率。条件支付模板再区分谁和、谁付、是否连庄。
        if key not in self._event_scores:
            samples, outcomes = [], []
            for event in EVENTS[1:]:
                for weight, payment in self.model.events.conditional(key, event, self.config.payment_samples):
                    label = event
                    if event == "hero_win":
                        label = "hero_tsumo" if payment.payer < 0 else "hero_ron"
                    samples.append((event, label, weight))
                    outcomes.append(payment.apply(table, self.player, accepted, False))
            self._event_scores[key] = list(zip(samples, self.evaluate.many(table, outcomes), strict=True))
        prob = dict(zip(EVENTS, map(float, probabilities), strict=True))
        branches = Counter()
        total = 0.
        for (event, label, weight), value in self._event_scores[key]:
            p = weight * prob[event]
            total += p * value
            branches[label] += p
        norm = prob["continue"] + branches.total()
        if norm <= 0:
            raise RuntimeError("没有可用的条件结算")
        return prob["continue"] / norm, total / norm, {k: v / norm for k, v in branches.items()}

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
        if draws and probabilities is not None:
            continuing, safe_value, events = self._transition(table, accepted, key, probabilities)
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

    def _native_value(self, game: Position, action: Action) -> float:
        if action.action_type in (ActionType.RON, ActionType.TSUMO):
            return 1.5
        score = native_action_score(game, action)
        global_value = OutcomeValue(self.model.rank, self.objective, game.player).current(
            Table.from_position(game))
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
            leaf_value = float(self.model.leaf.values(
                row, self.objective, Table.from_position(game).scores[game.player])[0])
            if self.objective == "points":
                leaf_value /= 1000
            score = 0.8 * leaf_value + 0.2 * global_value
        else:
            score = global_value
        if self.model.action is not None:
            probability = float(self.model.action.predict(action_features(game, [action]))[0, 1])
            score += 0.12 * (np.log(np.clip(probability, 1e-5, 1.0)) + 2.0)
        return float(np.clip(np.tanh(score), -1.5, 1.5))

    def choose_all(self, game: Position, native: list[Action],
                   discards: list[Discard]) -> Discard | Action | None:
        self.last_plan = None
        estimates: list[tuple[float, int, Discard | Action]] = []
        if discards:
            view = TurnView.from_position(game)
            self.last_plan = self.plan(view)
            values = {entry.action: entry.value for entry in self.last_plan.actions}
            estimates.extend((values[action], 1, action) for action in view.actions)
        estimates.extend((self._native_value(game, action), 0, action) for action in native)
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
