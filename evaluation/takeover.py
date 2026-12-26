"""在目标小局内接管本家和指定对手，并保持 Mortal 会话同步。"""

from time import perf_counter_ns

from opponents.mortal import MortalSeat, MortalTeacher
from simulator import Choice, Discard, Match, Policy, Position


class TakeoverSeat(MortalSeat):
    """记录本家接管点。Mortal 对照同样触发对手切换。"""

    def __init__(self, match: Match, teacher: MortalTeacher, agent: Policy | None, *, seat: int):
        super().__init__(match, teacher)
        self.agent = agent
        self.seat = seat
        self.active = False
        self.times = []
        self.depths = []
        self.triggered = 0
        self.first_prefix = None

    def on_riichi_declared(self, actor: int) -> None:
        """对手发出 reach 后、打出宣言牌前，切换本家与混合桌对手。"""
        if self.active or actor == self.seat:
            return
        self.triggered += 1
        self.active = True
        if self.first_prefix is None:
            self.first_prefix = self.match.public_trace()

    def react(self, position: Position) -> Choice:
        seat = position.player
        if not self.active:
            return super().react(position)
        if self.agent is None:
            begin = perf_counter_ns()
            chosen = super().react(position)
            mortal_ms = (perf_counter_ns() - begin) / 1e6
        else:
            self.teacher.observe(self.match.observations[seat], act=False)
        if self.agent is None:
            self.times.append(mortal_ms)
            return chosen
        begin = perf_counter_ns()
        action = self.agent.react(position)
        self.times.append((perf_counter_ns() - begin) / 1e6)
        if action not in position.actions:
            raise ValueError("接管策略必须返回本家的合法动作")
        plan = getattr(self.agent, "last_plan", None)
        if plan:
            self.depths.append(plan.depth)
        if isinstance(action, Discard) and action.riichi:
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
        self.using_mortal = True

    def react(self, position):
        self.using_mortal = not self.hero.active
        if self.using_mortal:
            return super().react(position)
        seat = position.player
        self.teacher.observe(self.match.observations[seat], act=False)
        action = self.agent.react(position)
        if action not in position.actions:
            raise ValueError("对手策略返回了不在 Position.actions 中的动作")
        if isinstance(action, Discard) and action.riichi:
            self.teacher.declare(seat, act=False)
        return action

    def choose_riichi_discard(self, position: Position, planned: Discard) -> Choice:
        # react 已把立直宣言送进该席的 Mortal 会话。下一次实际出牌由切换后的策略决定。
        if self.using_mortal and self.hero.active and len(position.actions) > 1:
            return self.agent.react(position)
        return planned
