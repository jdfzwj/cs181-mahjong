"""按天凤规则回放一场 MJAI 牌谱，逐次配对行动前的局面与实际弃牌。

read_mjai 在立直宣言前截取本家观测，把宣言和随后的弃牌合成一个动作。
若实际弃牌无法匹配合法动作，该小局的全部样本都会丢弃。
函数返回 Decision 列表和失败小局数，由调用方筛选立直后的选择。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from riichienv import Action, ActionType, GameRule, RiichiEnv
from riichienv.convert import tid_to_mjai

from simulator.history import PublicHistory
from simulator.position import Choice, Discard, Position, choice_map_from_observation, replay_discards

from .labels import EMPTY_TARGET, threat_target


class ParseError(Exception):
    pass


@dataclass
class Decision:
    position: Position
    shown: Discard
    target: tuple[tuple[float, ...], ...]


@dataclass
class ActionDecision:
    position: Position
    choices: list[Choice]
    shown: Choice
    index: int


def iter_hands(text: str) -> Iterator[list[dict]]:
    """按小局分组，保留结算事件。调用方完整读取后才提交样本。"""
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
            yield hand
            hand = None
        elif kind == "end_game" and hand is None:
            ended = True
        elif hand is not None and kind not in ("start_game", "start_kyoku", "end_game"):
            hand.append(event)
        else:
            raise ParseError(f"意外的 MJAI 事件 {kind}")
    if not ended:
        raise ParseError("未读到 end_game")


def read_mjai(text: str, labels: bool = True) -> tuple[list[Decision], int]:
    """一场 MJAI JSONL。每局独立回放，坏局的任何前缀都不参与训练。"""
    def collect(env, game, shown, double, _):
        target = threat_target(game, env.hands, double) if labels else EMPTY_TARGET
        return Decision(game, shown, target)

    decisions = []
    errors = 0
    for hand in iter_hands(text):
        try:
            decisions.extend(replay_discards_before_events(hand, collect))
        except (ParseError, ValueError, KeyError):
            errors += 1
    return decisions, errors


def replay_discards_before_events[T](
    events: list[dict], collect: Callable[[RiichiEnv, Position, Discard, set[int], int], T | None],
    *, active_only: bool = False,
) -> list[T]:
    """在每次实打弃牌前提取样本，允许离线调用方用引擎暗手标注。"""
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
    env.apply_event({"type": "start_game"})
    out = []
    pending = None
    double = set()
    history = PublicHistory()
    for index, event in enumerate(events):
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
            if not active_only or (history.accepted and not history.accepted & (1 << actor)):
                obs = env.get_observation(actor)
                actions = replay_discards(obs)
                game = Position.from_observation(obs, len(env.wall) - 14, actions, history)
                shown = next((a for a in actions if tid_to_mjai(a.uid) == pai
                              and a.riichi == (pending is not None)), None)
                if shown is None:
                    raise ParseError("牌谱弃牌不在合法候选中")
                row = collect(env, game, shown, double, index)
                if row is not None:
                    out.append(row)
            if pending:
                if not env.discards[actor] and not any(env.melds):
                    double.add(actor)
                env.apply_event(pending)
                pending = None
        env.apply_event(event)
        history = history.advance((event,))
    if pending:
        raise ParseError("缺少立直宣言牌")
    return out


def _normal_event(event: dict) -> dict:
    event = dict(event)
    # RiichiEnv 的动作 MJAI 不携带响应来源 target，来源不会改变候选动作本身。
    event.pop("target", None)
    if "consumed" in event:
        event["consumed"] = sorted(event["consumed"])
    return event


def _choice_for_event(choices: list[Choice], event: dict, pending: dict | None) -> Choice | None:
    kind = event["type"]
    if kind == "dahai":
        declare = pending is not None
        return next((choice for choice in choices
                     if isinstance(choice, Discard)
                     and choice.riichi == declare
                     and tid_to_mjai(choice.uid) == event["pai"]), None)
    target = _normal_event(event)
    candidates = []
    for choice in choices:
        if not isinstance(choice, Action):
            continue
        candidate = _normal_event(json.loads(choice.to_mjai()))
        if kind in ("ankan", "kakan") and "pai" not in target:
            candidate.pop("pai", None)
        if candidate == target:
            candidates.append(choice)
    if not candidates and kind == "hora":
        expected = ActionType.TSUMO if event.get("target") == event.get("actor") else ActionType.RON
        candidates = [choice for choice in choices if isinstance(choice, Action)
                      and choice.action_type == expected]
    if not candidates and kind == "none":
        candidates = [choice for choice in choices if isinstance(choice, Action)
                      and choice.action_type == ActionType.PASS]
    return candidates[0] if candidates else None


def replay_actions_before_events[T](
    events: list[dict], collect: Callable[[RiichiEnv, Position, list[Choice], Choice, dict, int], T | None],
    *, active_only: bool = False,
) -> list[T]:
    """在每个可行动事件前提取完整合法动作集合和真实动作。

    牌谱没有显式记录“未鸣牌”的跳过动作，因此只有 MJAI 中出现的 none、
    chi、pon、杠、hora、ryukyoku 和 dahai 会产生样本。实际训练时每行仍保留
    当前窗口的全部合法候选，标签只标记一个真实选择。
    """
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
    env.apply_event({"type": "start_game"})
    out = []
    pending = None
    history = PublicHistory()
    active_seats = set()
    action_events = {"dahai", "chi", "pon", "daiminkan", "ankan", "kakan", "kita",
                     "hora", "ryukyoku", "none"}
    for index, event in enumerate(events):
        kind = event["type"]
        if kind == "reach":
            pending = event
            continue
        if kind in ("hora", "ryukyoku") and not event.get("actor") is not None:
            # 终局事件没有行动者时无法构造本家可见候选，直接交给引擎收尾。
            env.apply_event(event)
            break
        if kind in action_events:
            actor = event.get("actor")
            if active_only and actor is not None and actor not in active_seats:
                if (history.accepted.bit_count() == 1
                        and not history.accepted & (1 << actor)):
                    active_seats.add(actor)
            collect_actor = actor is not None and (not active_only or actor in active_seats)
            if collect_actor:
                obs = env.get_observation(actor)
                mapping = choice_map_from_observation(env, obs)
                choices = list(mapping)
                position = Position.from_observation(obs, len(env.wall) - 14, choices, history)
                shown = _choice_for_event(choices, event, pending)
                if shown is not None:
                    row = collect(env, position, choices, shown, event, index)
                    if row is not None:
                        out.append(row)
                elif kind not in ("none",):
                    # 牌谱动作不在引擎候选中时，保留原函数的“整局丢弃”语义。
                    raise ParseError(f"完整动作不在合法候选中 {event}")
        if pending:
            if kind == "dahai" and pending.get("actor") == event.get("actor"):
                env.apply_event(pending)
                pending = None
            elif kind != "dahai":
                raise ParseError("立直和宣言牌座位不符")
        env.apply_event(event)
        history = history.advance((event,))
        if kind in ("hora", "ryukyoku"):
            break
    if pending:
        raise ParseError("缺少立直宣言牌")
    return out
