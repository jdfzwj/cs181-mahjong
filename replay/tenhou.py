"""按天凤规则回放 MJAI 牌谱，配对行动前的局面和实际选择。

read_mjai 在立直宣言前截取本家观测，把宣言和随后的弃牌合成一个动作。
若实际弃牌无法匹配合法动作，该小局的全部样本都会丢弃。
全动作回放也保留鸣牌、和牌及可确认的跳过和中途流局选择。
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
            actor = event["actor"]
            if pending and pending["actor"] != actor:
                raise ParseError("立直和宣言牌座位不符")
            if not active_only or (history.accepted and not history.accepted & (1 << actor)):
                obs = env.get_observation(actor)
                actions = replay_discards(obs)
                game = Position.from_observation(obs, len(env.wall) - 14, actions, history)
                shown = _choice_for_event(actions, event, pending, obs.drawn_tile)
                if shown is None:
                    raise ParseError("牌谱弃牌不在合法候选中")
                row = collect(env, game, shown, double, index)
                if row is not None:
                    out.append(row)
            if pending:
                if not env.discards[actor] and not any(env.melds):
                    double.add(actor)
                env.apply_event(pending)
                history = history.advance((pending,))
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


def _choice_for_event(choices: list[Choice], event: dict, pending: dict | None,
                      draw: int | None) -> Choice | None:
    kind = event["type"]
    if kind == "dahai":
        declare = pending is not None
        options = [choice for choice in choices if isinstance(choice, Discard)
                   and choice.riichi == declare and tid_to_mjai(choice.uid) == event["pai"]]
        if options:
            return next((choice for choice in options
                         if (choice.uid == draw) == event.get("tsumogiri")), options[0])
        return None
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
    if not candidates and kind == "ryukyoku":
        candidates = [choice for choice in choices if isinstance(choice, Action)
                      and choice.action_type == ActionType.KYUSHU_KYUHAI]
    return candidates[0] if candidates else None


def replay_actions_before_events[T](
    events: list[dict], collect: Callable[[RiichiEnv, Position, list[Choice], Choice, dict, int, bool], T | None],
    *, active_only: bool = False, on_response: Callable | None = None,
) -> list[T]:
    """在每个可行动事件前提取完整合法动作集合和真实动作。

    无人截断响应且牌谱继续摸牌时，可确定有响应机会的玩家选择了跳过。
    有人鸣牌或和牌时，只标记可观测到的选择。
    """
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
    env.apply_event({"type": "start_game"})
    out = []
    pending = None
    history = PublicHistory()
    active_seats = set()
    action_events = {"dahai", "chi", "pon", "daiminkan", "ankan", "kakan", "kita",
                     "hora", "ryukyoku", "none"}

    def collect_choice(obs, event, index):
        actor = obs.player_id
        # 局外的和牌也提供支付标签。
        if active_only and actor not in active_seats and event["type"] != "hora":
            return
        choices = list(choice_map_from_observation(env, obs))
        shown = _choice_for_event(choices, event, pending, obs.drawn_tile)
        if shown is None:
            if event["type"] != "none":
                raise ParseError(f"完整动作不在合法候选中 {event}")
            return
        if len(choices) == 1 and event["type"] == "none":
            return
        position = Position.from_observation(obs, len(env.wall) - 14, choices, history)
        row = collect(env, position, choices, shown, event, index, actor in active_seats)
        if row is not None:
            out.append(row)

    for index, event in enumerate(events):
        kind = event["type"]
        if kind == "reach":
            pending = event
            continue
        if kind == "hora":
            # 多家荣和共用同一响应窗口。结算第一家前保留其他赢家的观测。
            for j in range(index, len(events)):
                win = events[j]
                if win["type"] != "hora":
                    break
                collect_choice(env.get_observation(win["actor"]), win, j)
            break
        if kind == "ryukyoku" and event.get("actor") is None:
            reason = str(event.get("reason") or "").lower()
            if reason in ("kyushukyuhai", "kyushu_kyuhai"):
                actor = env.current_player
                collect_choice(env.get_observation(actor), {**event, "actor": actor}, index)
            elif not reason and events[index - 1]["type"] == "tsumo":
                # 缺少流局原因的牌谱仍保留摸牌后直接结束的九种九牌。
                actor = events[index - 1]["actor"]
                obs = env.get_observation(actor)
                if any(action.action_type == ActionType.KYUSHU_KYUHAI for action in obs.legal_actions()):
                    collect_choice(obs, {**event, "actor": actor}, index)
            break
        if kind in action_events:
            actor = event.get("actor")
            if actor is not None:
                collect_choice(env.get_observation(actor), event, index)
        declaration = pending is not None
        if declaration:
            if kind != "dahai" or pending["actor"] != event.get("actor"):
                raise ParseError("立直和宣言牌座位不符")
            env.apply_event(pending)
            history = history.advance((pending,))
            pending = None
        env.apply_event(event)
        history = history.advance((event,))
        if declaration:
            active_seats.update(seat for seat in range(4) if seat != event["actor"])
        if kind == "ryukyoku":
            break
        if kind not in ("dahai", "ankan", "kakan") or not env.active_players:
            continue
        following = {}
        passed = set()
        for item in events[index + 1:]:
            if item["type"] == "none":
                passed.add(item.get("actor"))
            elif item["type"] not in ("dora", "reach_accepted"):
                following = item
                break
        for actor in env.active_players:
            if actor == event["actor"] or actor not in active_seats:
                continue
            obs = env.get_observation(actor)
            if on_response is not None:
                choices = list(choice_map_from_observation(env, obs))
                if len(choices) > 1:
                    position = Position.from_observation(obs, len(env.wall) - 14, choices, history)
                    on_response(position, index, following)
            if actor not in passed and (following.get("type") == "tsumo"
                    or (following.get("type") == "ryukyoku" and len(env.wall) == 14)):
                collect_choice(obs, {"type": "none", "actor": actor}, index)
    if pending:
        raise ParseError("缺少立直宣言牌")
    return out
