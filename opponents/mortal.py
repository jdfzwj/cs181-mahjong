"""在 RiichiEnv 与 Mortal S42 之间转换各座位的观测和动作。

MortalTeacher.open 为各座位建立独立会话，共用一份模型权重。choose 只传入
该座位可见的 MJAI 事件，再从合法动作中匹配模型回复。若模型宣言立直，
则在该座位会话中查询宣言牌，合并成一个 Discard 返回。
"""

from __future__ import annotations

import sys
from pathlib import Path

from riichienv import Action, ActionType, Observation
from riichienv.convert import tid_to_mjai

from simulator import Choice, Discard, Match, Position

ROOT = Path(__file__).resolve().parents[1] / "Mortal" / "Mortal-S42"


class MortalTeacher:
    def __init__(self, root: Path | None = None, device: str = "cpu") -> None:
        self.root = root or ROOT
        self.device = device
        self._engine = None

    def open(self) -> None:
        root = str(self.root)
        if root not in sys.path:
            sys.path.insert(0, root)
        from inference import Session, load_engine

        if self._engine is None:
            self._engine = load_engine(self.device)
        self.sessions = [Session(self._engine, seat) for seat in range(4)]
        self.history = [[] for _ in range(4)]

    def observe(self, obs: Observation, *, act: bool = True) -> dict | None:
        return self._feed(obs.player_id, obs.events, act)

    def resume(self, prefix) -> None:
        self.open()
        for seat, events in enumerate(prefix):
            if events and self._feed(seat, events, False) is not None:
                raise RuntimeError("历史回放时 Mortal 意外出牌")

    def _feed(self, seat, events, act):
        reply = None
        if not self.history[seat]:
            start = next(i for i, e in enumerate(events) if e["type"] == "start_kyoku")
            events = [{"type": "start_game"}, *events[start:]]
        for i, event in enumerate(events):
            if event["type"] == "tsumo" and event["actor"] != seat and event["pai"] != "?":
                raise RuntimeError("观测暴露了对手摸牌")
            if event["type"] == "start_kyoku" and any(
                any(tile != "?" for tile in hand) for j, hand in enumerate(event["tehais"]) if j != seat
            ):
                raise RuntimeError("观测暴露了对手配牌")
            if event["type"] == "start_game":
                event = dict(event, names=["0", "1", "2", "3"])
            self.history[seat].append(event)
            # 引擎只询问最后一个事件。接管期间仅同步本家能看到的真实历史。
            reply = self.sessions[seat].react(dict(event, can_act=act and i == len(events) - 1))

        return reply

    def declare(self, seat: int, *, act: bool) -> dict | None:
        # Match.step 合并宣言与弃牌，本家的下一次观测从宣言牌开始。
        event = {"type": "reach", "actor": seat}
        self.history[seat].append(event)
        return self.sessions[seat].react(dict(event, can_act=act))

    def choose(self, obs: Observation, actions: list[Choice]) -> Choice:
        seat = obs.player_id
        reply = self.observe(obs) or {"type": "none", "actor": seat}
        declare = reply["type"] == "reach"
        if declare:
            reply = self.declare(seat, act=True)
            if not reply or reply["type"] != "dahai":
                raise RuntimeError("Mortal 没有给出立直宣言牌")
        if reply["type"] == "dahai":
            options = [a for a in actions if isinstance(a, Discard) and a.riichi == declare
                       and tid_to_mjai(a.uid) == reply["pai"]]
            if options:
                return next((a for a in options if (a.uid == obs.drawn_tile) == reply.get("tsumogiri")), options[0])
        else:
            selected = obs.select_action_from_mjai(reply)
            for action in actions:
                if not isinstance(action, Action):
                    continue
                if selected is not None and selected.to_mjai() == action.to_mjai():
                    return action
                if reply["type"] == "none" and action.action_type == ActionType.PASS:
                    return action
        raise ValueError(f"Mortal 返回非法动作，座位 {seat}，动作 {reply}")


class MortalSeat:
    """从 Match 取得当前座位的隔离观测，MortalTeacher 为四席维护独立会话。"""

    def __init__(self, match: Match, teacher: MortalTeacher):
        self.match = match
        self.teacher = teacher

    def react(self, position: Position) -> Choice:
        obs = self.match.observations[position.player]
        return self.teacher.choose(obs, position.actions)
