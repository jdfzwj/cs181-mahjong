"""按指定规则推进四人对局，默认使用雀魂半庄。

Match 为每个需要行动的座位生成 Position，收齐同一时刻的选择后交给引擎裁决。
策略可以返回弃牌、联合立直弃牌或 RiichiEnv 原生动作。联合立直动作由
Match.step 拆成宣言和宣言牌两步提交。
每局结束时，Match.hands 记录该局的结算事件和四家点数。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from typing import Protocol

from riichienv import Action, ActionType, GameRule, RiichiEnv

from .history import PublicHistory
from .position import Choice, Discard, Position, choice_map_from_observation

MODES = {"single": "default", "tonpuu": "4p-red-east", "hanchan": "4p-red-half"}


def _action_order(action: Action) -> tuple:
    return int(action.action_type), action.tile, action.consume_tiles


@dataclass
class HandResult:
    kyoku: int
    honba: int
    scores: list[int]
    events: list[dict]


class Policy(Protocol):
    """策略只接收当前座位的观测，并从其中的合法动作中选择一个。"""

    def react(self, position: Position, /) -> Choice: ...


class Match:
    def __init__(self, mode: str = "hanchan", *, seed: int | None = None, kyoku: int = 0,
                 honba: int = 0, sticks: int = 0, scores: list[int] | None = None,
                 wall: list[int] | None = None, rule: GameRule | None = None):
        if mode not in MODES:
            raise ValueError(f"未知赛制 {mode}")
        if wall is not None and sorted(wall) != list(range(136)):
            raise ValueError("牌山必须是 0 到 135 的排列")
        self.mode = mode
        self.env = RiichiEnv(game_mode=MODES[mode], rule=rule or GameRule.default_mjsoul(), validate_actions=True)
        self.observations = self.env.reset(
            seed=seed, wall=wall, oya=kyoku % 4, round_wind=kyoku // 4, honba=honba, kyotaku=sticks, scores=scores,
        )
        self.hands: list[HandResult] = []
        self._history = [PublicHistory() for _ in range(4)]
        self._prepare()

    @property
    def scores(self) -> list[int]:
        return self.env.scores()

    @property
    def sticks(self) -> int:
        return self.env.riichi_sticks

    @property
    def finished(self) -> bool:
        return self.env.done()

    @property
    def kyoku(self) -> int:
        return self.env.round_wind * 4 + self.env.kyoku_idx

    @property
    def live_count(self) -> int:
        return len(self.env.wall) - 14

    def _prepare(self) -> None:
        self.positions: dict[int, Position] = {}
        self._native: dict[int, dict[Choice, Action]] = {}
        if self.finished:
            return
        # 固定并发行动者和等价动作的顺序，避免共享同一个随机策略时改变采样顺序。
        for seat, obs in sorted(self.observations.items()):
            options = choice_map_from_observation(self.env, obs)
            self._native[seat] = options
            events = [json.loads(item) for item in obs.new_events()]
            self._history[seat] = self._history[seat].advance(events)
            self.positions[seat] = Position.from_observation(
                obs, self.live_count, list(options), self._history[seat],
            )
        if not self.positions:
            raise RuntimeError("RiichiEnv 未返回行动者")

    def step(self, choices: dict[int, Choice], *,
             on_riichi_discarded: Callable[[int], None] | None = None) -> HandResult | None:
        """一并提交响应。宣言牌提交后通知调用方，再由策略处理其响应。"""
        if self.finished or choices.keys() != self.positions.keys():
            raise ValueError("须为当前所有行动者各提供一个动作")
        try:
            actions = {p: self._native[p][a] for p, a in choices.items()}
        except KeyError as exc:
            raise ValueError("动作不在当前合法集合中") from exc
        previous = self.kyoku, self.env.honba
        self.observations = self.env.step(actions)
        for seat, choice in choices.items():
            if isinstance(choice, Discard) and choice.riichi:
                observation = self.observations[seat]
                events = [json.loads(item) for item in observation.new_events()]
                self._history[seat] = self._history[seat].advance(events)
                discard = next((a for a in observation.legal_actions()
                                if a.action_type == ActionType.DISCARD and a.tile == choice.uid), None)
                if discard is None:
                    raise ValueError("立直宣言牌必须从当前合法弃牌中选择")
                self.observations = self.env.step({seat: discard})
                if on_riichi_discarded is not None:
                    on_riichi_discarded(seat)
        result = None
        if self.finished or previous != (self.kyoku, self.env.honba):
            # 半庄模式下引擎可能已发了下一局。只向外提供上一局的结算事件。
            events = []
            for event in reversed(self.env.mjai_log):
                if event["type"] in ("hora", "ryukyoku"):
                    events.append(event)
                elif events:
                    break
            result = HandResult(*previous, self.scores, events[::-1])
            self.hands.append(result)
        self._prepare()
        return result

    def public_trace(self) -> list[dict]:
        """用于比较试验开局。只保留事发时四家都能看到的牌。"""
        events = []
        for event in self.env.mjai_log:
            if event["type"] == "start_kyoku":
                event = {key: value for key, value in event.items() if key != "tehais"}
            elif event["type"] == "tsumo":
                event = {key: value for key, value in event.items() if key != "pai"}
            events.append(event)
        return events

    def play_hand(self, agents: Sequence[Policy]) -> HandResult:
        """从当前决策点打到本局结算。同一响应窗口的所有选择一起提交。"""
        if self.finished or len(agents) != 4:
            raise ValueError("需要未结束的对局和四家策略")
        listeners = [callback for agent in agents
                     if (callback := getattr(agent, "on_riichi_discarded", None)) is not None]

        def on_riichi_discarded(actor: int) -> None:
            for notify in listeners:
                notify(actor)

        callback = on_riichi_discarded if listeners else None
        while True:
            choices = {seat: agents[seat].react(pos) for seat, pos in self.positions.items()}
            result = self.step(choices, on_riichi_discarded=callback)
            legal_ron = {
                position.pending_actor
                for position in self.positions.values()
                if position.pending_actor is not None
                and any(isinstance(action, Action) and action.action_type == ActionType.RON
                        for action in position.actions)
            }
            if result is not None:
                legal_ron.update(
                    event["target"] for event in result.events
                    if event["type"] == "hora" and event.get("target") is not None
                )
                immediate_settlement = {
                    "kyoku": result.kyoku,
                    "honba": result.honba,
                    "scores": list(result.scores),
                    "events": [
                        {key: event[key] for key in ("type", "actor", "target") if key in event}
                        for event in result.events
                    ],
                }
            else:
                immediate_settlement = None
            for seat, agent in enumerate(agents):
                on_step = getattr(agent, "on_step", None)
                if on_step is not None and seat in choices:
                    on_step(choices[seat], seat in legal_ron, immediate_settlement)
            if result is not None:
                for seat, agent in enumerate(agents):
                    callback = getattr(agent, "on_hand_end", None)
                    if callback is not None:
                        callback(seat, result.scores[seat])
                return result

    def play(self, agents: Sequence[Policy]) -> None:
        while not self.finished:
            self.play_hand(agents)
