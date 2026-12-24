"""按天凤规则回放一场 MJAI 牌谱，逐次配对行动前的局面与实际弃牌。

read_mjai 在立直宣言前截取本家观测，把宣言和随后的弃牌合成一个动作。
若实际弃牌无法匹配合法动作，该小局的全部样本都会丢弃。
函数返回 Decision 列表和失败小局数，由调用方筛选立直后的选择。
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from riichienv import GameRule, RiichiEnv
from riichienv.convert import tid_to_mjai

from simulator.position import Discard, Position, replay_discards

from .labels import EMPTY_TARGET, threat_target


class ParseError(Exception):
    pass


@dataclass
class Decision:
    position: Position
    shown: Discard
    target: tuple[tuple[float, ...], ...]


def read_mjai(text: str, labels: bool = True) -> tuple[list[Decision], int]:
    """一场 MJAI JSONL。每局独立回放，坏局的任何前缀都不参与训练。"""
    decisions = []
    errors = 0
    hand = None
    started = ended = False
    for line in text.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        kind = event["type"]
        if kind == "start_game" and not started:
            started = True
        elif not started or ended:
            raise ParseError("MJAI 对局边界不完整")
        elif kind == "start_kyoku" and hand is None:
            hand = [event]
        elif kind == "end_kyoku" and hand is not None:
            try:
                decisions.extend(_replay(hand, labels))
            except (ParseError, ValueError, KeyError):
                errors += 1
            hand = None
        elif kind == "end_game" and hand is None:
            ended = True
        elif hand is not None and kind not in ("start_game", "start_kyoku", "end_game"):
            hand.append(event)
        else:
            raise ParseError(f"意外的 MJAI 事件 {kind}")
    if not ended:
        raise ParseError("未读到 end_game")
    return decisions, errors


def _replay(events, labels: bool) -> list[Decision]:
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
    env.apply_event({"type": "start_game"})
    out = []
    pending = None
    double = set()
    for event in events:
        kind = event["type"]
        if kind in ("hora", "ryukyoku"):
            break
        if kind == "reach":
            # 模型联合预测立直和弃牌，观测必须截在宣言之前。
            pending = event
            continue
        if kind == "dahai":
            actor, pai = event["actor"], event["pai"]
            if pending and pending["actor"] != actor:
                raise ParseError("立直和宣言牌座位不符")
            obs = env.get_observation(actor)
            actions = replay_discards(obs)
            game = Position.from_observation(obs, len(env.wall) - 14, actions)
            shown = next((a for a in actions if tid_to_mjai(a.uid) == pai
                          and a.riichi == (pending is not None)), None)
            if shown is None:
                raise ParseError("牌谱弃牌不在合法候选中")
            target = threat_target(game, env.hands, double) if labels else EMPTY_TARGET
            out.append(Decision(game, shown, target))
            if pending:
                if not env.discards[actor] and not any(env.melds):
                    double.add(actor)
                env.apply_event(pending)
                pending = None
        env.apply_event(event)
    if pending:
        raise ParseError("缺少立直宣言牌")
    return out
