"""在目标小局内接管本家和指定对手，并保持 Mortal 会话同步。"""

from dataclasses import replace
from time import perf_counter_ns

from riichienv import Action, ActionType

from decision.state import TurnView
from opponents.mortal import MortalSeat, MortalTeacher
from simulator import Choice, Discard, Match, Policy, Position


class TakeoverSeat(MortalSeat):
    """记录每局的接管点。若指定实验策略，仅替换本家的主动弃牌。"""

    def __init__(self, match: Match, teacher: MortalTeacher, agent: Policy | None):
        super().__init__(match, teacher)
        self.agent = agent
        self.active = False
        self.times = []
        self.depths = []
        self.threats = []
        self.triggered = 0
        self.first_prefix = None

    def react(self, position: Position) -> Choice:
        seat = position.player
        discards = position.discards
        if not discards or not position.history.accepted:
            return super().react(position)
        view = TurnView.from_position(position)
        if not view.post_riichi_choice or (not self.active and position.history.accepted.bit_count() != 1):
            return super().react(position)
        chosen = None
        if any(isinstance(a, Action) and a.action_type in (ActionType.TSUMO, ActionType.ANKAN, ActionType.KAKAN)
               for a in position.actions):
            chosen = super().react(position)
            if not isinstance(chosen, Discard):
                return chosen
            if chosen.riichi:
                # 宣言已送入会话，不能再用实验策略撤回。
                return chosen
        elif self.agent is not None:
            self.teacher.observe(self.match.observations[seat], act=False)
        if not self.active:
            self.triggered += 1
            self.active = True
            if self.first_prefix is None:
                self.first_prefix = list(self.match.env.mjai_log)
        if self.agent is None:
            return chosen if chosen is not None else super().react(position)
        begin = perf_counter_ns()
        action = self.agent.react(replace(position, actions=discards.copy()))
        self.times.append((perf_counter_ns() - begin) / 1e6)
        if not isinstance(action, Discard) or action not in discards:
            raise ValueError("接管策略必须返回本家的合法弃牌或追立动作")
        plan = getattr(self.agent, "last_plan", None)
        if plan:
            self.depths.append(plan.depth)
        self.threats.append(position.history.accepted.bit_count())
        if action.riichi:
            self.teacher.declare(seat, act=False)
        return action

    def on_hand_end(self, seat: int, score: int):
        self.active = False
        callback = getattr(self.agent, "on_hand_end", None)
        if callback:
            callback(seat, score)


class SwitchingOpponent(MortalSeat):
    """本家接管后改用指定对手策略，同时持续同步本席的 Mortal 会话。"""

    def __init__(self, match, teacher, hero, agent):
        super().__init__(match, teacher)
        self.hero, self.agent = hero, agent

    def react(self, position):
        if not self.hero.active:
            return super().react(position)
        seat = position.player
        self.teacher.observe(self.match.observations[seat], act=False)
        action = self.agent.react(position)
        if isinstance(action, Discard) and action.riichi:
            self.teacher.declare(seat, act=False)
        return action
