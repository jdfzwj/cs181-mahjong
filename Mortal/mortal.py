"""在 RiichiEnv 与 Mortal S42 之间转换各座位的观测和动作。

MortalTeacher.open 为各座位建立独立会话，共用一份模型权重。choose 只传入
该座位可见的 MJAI 事件，再从合法动作中匹配模型回复。若模型宣言立直，
则用临时会话查询宣言牌，合并成一个 Discard 返回。
"""

from __future__ import annotations

import sys
from pathlib import Path

from riichienv import Action, ActionType, Observation
from riichienv.convert import tid_to_mjai

from simulator import Choice, Discard

ROOT = Path(__file__).resolve().parent / "Mortal-S42"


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

    def observe(self, obs: Observation) -> dict | None:
        seat = obs.player_id
        reply = None
        events = obs.events
        if not self.history[seat]:
            start = next(i for i, e in enumerate(events) if e["type"] == "start_kyoku")
            events = [{"type": "start_game"}, *events[start:]]
        for event in events:
            if event["type"] == "start_game":
                event = dict(event, names=["0", "1", "2", "3"])
            self.history[seat].append(event)
            reply = self.sessions[seat].react(event)

        return reply

    def choose(self, obs: Observation, actions: list[Choice]) -> Choice:
        seat = obs.player_id
        reply = self.observe(obs) or {"type": "none", "actor": seat}
        declare = reply["type"] == "reach"
        if declare:
            # 在独立会话中查询宣言牌，主会话只接收引擎确认的事件。
            from inference import Session

            preview = Session(self._engine, seat)
            for event in self.history[seat]:
                preview.react(event)
            reply = preview.react(reply)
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
