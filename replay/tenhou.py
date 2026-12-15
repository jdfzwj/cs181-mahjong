"""天凤 MJAI 与旧 XML 共用 RiichiEnv 回放。全知手牌仅用于离线监督标签。"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from riichienv import GameRule, RiichiEnv
from riichienv.convert import tid_to_mjai

from models.encoding import EncodedTurn, TableView
from simulator.position import Discard, Position, replay_discards

from .labels import EMPTY_TARGET, threat_target

DRAW = "TUVW"
DISCARD = "DEFG"


class ParseError(Exception):
    pass


@dataclass
class Decision:
    view: EncodedTurn
    shown: Discard
    target: tuple[tuple[float, ...], ...]

    @property
    def table(self) -> TableView:
        return self.view.table


def suitable(type_code: int) -> bool:
    return (type_code & 0x02) == 0 and (type_code & 0x04) == 0 and (type_code & 0x10) == 0


def decode_meld(m: int) -> tuple[str, tuple[int, ...], int, int | None]:
    source = m & 3
    if m & 0x4:
        packed = m >> 10
        called_at = packed % 3
        packed //= 3
        base = (packed // 7) * 9 + packed % 7
        offsets = ((m >> 3) & 3, (m >> 5) & 3, (m >> 7) & 3)
        tiles = tuple((base + i) * 4 + offsets[i] for i in range(3))
        return "chi", tiles, source, tiles[called_at]
    if m & 0x8:
        packed = m >> 9
        called_at = packed % 3
        kind = packed // 3
        unused = (m >> 5) & 3
        tiles = tuple(kind * 4 + i for i in range(4) if i != unused)
        return "pon", tiles, source, tiles[called_at]
    if m & 0x10:
        kind = (m >> 9) // 3
        added = kind * 4 + ((m >> 5) & 3)
        tiles = tuple(kind * 4 + i for i in range(4))
        return "kakan", tiles, source, added
    kind = (m >> 8) // 4
    tiles = tuple(kind * 4 + i for i in range(4))
    return ("ankan" if source == 0 else "daiminkan"), tiles, source, None


def read_match(text: str, labels: bool = True) -> tuple[list[Decision], int]:
    root = ET.fromstring(text)
    type_code = 0
    for elem in root:
        if elem.tag == "GO":
            type_code = int(elem.attrib.get("type", "0"))
            break
    if not suitable(type_code):
        return [], 0
    decisions: list[Decision] = []
    errors = 0
    hand: list[ET.Element] = []
    started = False
    for elem in root:
        if elem.tag == "INIT":
            if started:
                errors += _consume(hand, decisions, labels)
            hand = [elem]
            started = True
            continue
        if started:
            hand.append(elem)
    if started:
        errors += _consume(hand, decisions, labels)
    return decisions, errors


def _consume(hand: list[ET.Element], decisions: list[Decision], labels: bool) -> int:
    try:
        decisions.extend(_hand(hand, labels))
    except ParseError:
        return 1
    return 0


def _hand(elems: list[ET.Element], labels: bool) -> list[Decision]:
    return _replay(_xml_events(elems), labels)


def _xml_events(elems: list[ET.Element]):
    """历史 mjlog 文件只负责转码，决策提取逻辑与原生 MJAI 共用。"""
    attrs = elems[0].attrib
    seed = [int(part) for part in attrs["seed"].split(",")]
    yield {
        "type": "start_kyoku", "bakaze": "ESWN"[seed[0] // 4], "kyoku": seed[0] % 4 + 1,
        "honba": seed[1], "kyotaku": seed[2], "oya": int(attrs["oya"]),
        "scores": [int(part) * 100 for part in attrs["ten"].split(",")],
        "dora_marker": tid_to_mjai(seed[5]),
        "tehais": [[tid_to_mjai(int(t)) for t in attrs[f"hai{i}"].split(",")] for i in range(4)],
    }
    last_draw = last_discard = None
    for elem in elems[1:]:
        tag = elem.tag
        if tag in ("AGARI", "RYUUKYOKU"):
            break
        if tag == "DORA":
            yield {"type": "dora", "dora_marker": tid_to_mjai(int(elem.attrib["hai"]))}
        elif tag == "REACH":
            kind = "reach" if elem.attrib["step"] == "1" else "reach_accepted"
            yield {"type": kind, "actor": int(elem.attrib["who"])}
        elif tag == "N":
            actor = int(elem.attrib["who"])
            kind, tiles, source, called = decode_meld(int(elem.attrib["m"]))
            event = {"type": kind, "actor": actor}
            if kind == "daiminkan":
                called = last_discard
            if kind in ("chi", "pon", "daiminkan"):
                if called != last_discard or called not in tiles:
                    raise ParseError("鸣牌与弃牌不符")
                event["target"] = (actor + source) % 4
            if called is not None:
                event["pai"] = tid_to_mjai(called)
            event["consumed"] = [tid_to_mjai(t) for t in tiles if t != called]
            yield event
            last_draw = None
        elif tag[:1] in DRAW and tag[1:].isdigit():
            last_draw = int(tag[1:])
            yield {"type": "tsumo", "actor": DRAW.index(tag[0]), "pai": tid_to_mjai(last_draw)}
        elif tag[:1] in DISCARD and tag[1:].isdigit():
            actor = DISCARD.index(tag[0])
            last_discard = int(tag[1:])
            yield {"type": "dahai", "actor": actor, "pai": tid_to_mjai(last_discard),
                   "tsumogiri": last_draw == last_discard}
        elif tag not in ("UN", "BYE") and tag[:1] in DRAW + DISCARD:
            raise ParseError(tag)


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
            view = EncodedTurn(game, actions)
            shown = next((a for a in actions if tid_to_mjai(a.uid) == pai
                          and a.riichi == (pending is not None)), None)
            if shown is None:
                raise ParseError("牌谱弃牌不在合法候选中")
            target = threat_target(game, env.hands, double) if labels else EMPTY_TARGET
            out.append(Decision(view, shown, target))
            if pending:
                if not env.discards[actor] and not any(env.melds):
                    double.add(actor)
                env.apply_event(pending)
                pending = None
        env.apply_event(event)
    if pending:
        raise ParseError("缺少立直宣言牌")
    return out
