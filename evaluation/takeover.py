"""在目标小局内接管本家，并保持 Mortal 会话同步。"""

from time import perf_counter_ns

from opponents.mortal import MortalSeat, MortalTeacher
from simulator import Choice, Discard, Match, Policy, Position


class TakeoverSeat(MortalSeat):
    """记录本家接管点。Mortal 对照使用相同窗口统计成绩。"""

    def __init__(self, match: Match, teacher: MortalTeacher, agent: Policy | None, *, seat: int):
        super().__init__(match, teacher)
        self.agent = agent
        self.seat = seat
        self.active = False
        self.times = []
        self.triggered = 0
        self.first_prefix = None

    def on_riichi_discarded(self, actor: int) -> None:
        """对手打出宣言牌后，切换本家策略。"""
        if self.active or actor == self.seat:
            return
        self.triggered += 1
        self.active = True
        if self.first_prefix is None:
            prefix = self.match.public_trace()
            # 无人可以响应时，引擎可能已经记录了立直成立及下一家的摸牌。
            while prefix[-1]["type"] != "dahai":
                prefix.pop()
            self.first_prefix = prefix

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
        if isinstance(action, Discard) and action.riichi:
            self.teacher.declare(seat, act=False)
        return action

    def on_hand_end(self, seat: int, score: int):
        self.active = False
        callback = getattr(self.agent, "on_hand_end", None)
        if callback:
            callback(seat, score)


class LineupSeat(MortalSeat):
    """当前小局触发前跟随 Mortal，触发后切换到指定对手策略。"""

    def __init__(self, match: Match, teacher: MortalTeacher, agent: Policy | None,
                 *, hero_seat: int):
        super().__init__(match, teacher)
        self.agent = agent
        self.hero_seat = hero_seat
        self.active = False

    def on_riichi_discarded(self, actor: int) -> None:
        if actor != self.hero_seat:
            self.active = True

    def react(self, position: Position) -> Choice:
        if not self.active or self.agent is None:
            return super().react(position)
        seat = position.player
        self.teacher.observe(self.match.observations[seat], act=False)
        action = self.agent.react(position)
        if action not in position.actions:
            raise ValueError("阵容策略必须返回当前合法动作")
        if isinstance(action, Discard) and action.riichi:
            self.teacher.declare(seat, act=False)
        return action

    def on_hand_end(self, seat: int, score: int) -> None:
        self.active = False
        callback = getattr(self.agent, "on_hand_end", None)
        if callback:
            callback(seat, score)
