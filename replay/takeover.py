"""从凤凰卓第一家立直成立时随机选定一名对手，恢复到其首次主动弃牌。

只固定接管前的配牌、摸牌和已经翻开的指示牌。未揭示的牌重新洗入牌山，
再用正常的引擎动作重演前缀，保留鸣牌、振听、立直棒和公开历史。
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from riichienv import Action, ActionType, GameRule
from riichienv.convert import tid_to_mjai

from decision import TurnView
from decision.hanchan import Table
from simulator import Discard, Match, Position

from .houou import GameLog
from .settlement import start_table
from .tenhou import ParseError, iter_hands

CALLS = {"chi", "pon", "daiminkan"}
KANS = {"ankan", "kakan", "daiminkan"}


@dataclass
class Scenario:
    index: int
    seat: int
    declarer: int
    seed: int
    match: Match

    def descriptor(self) -> dict:
        return {"hand": self.index, "seat": self.seat, "declarer": self.declarer, "wall_seed": self.seed}


def scenarios(game: GameLog, seed: int, counts: Counter) -> Iterator[Scenario]:
    """每小局最多一次，不按结算、手牌好坏或之后是否追立筛选。"""
    for index, events in enumerate(iter_hands(game.events)):
        counts["hands"] += 1
        first = next((i for i, e in enumerate(events) if e["type"] == "reach_accepted"), None)
        if first is None:
            counts["no_riichi"] += 1
            continue
        counts["with_riichi"] += 1
        key = f"{seed}/{game.deal}/{index}".encode()
        rng = random.Random(hashlib.blake2b(key, digest_size=16).digest())
        declarer = events[first]["actor"]
        seat = (declarer + rng.randint(1, 3)) % 4
        wall_seed = rng.getrandbits(63)
        for i in range(first + 1, len(events)):
            event = events[i]
            if event["type"] == "reach_accepted":
                counts["second_riichi"] += 1
                break
            if event["type"] in ("hora", "ryukyoku", "end_kyoku"):
                counts["ended_before_turn"] += 1
                break
            if event.get("actor") != seat or event["type"] not in ("tsumo", "chi", "pon"):
                continue
            try:
                match = restore(events[:i + 1], wall_seed)
                if set(match.positions) != {seat}:
                    raise ParseError("行动座位不符")
                pos = match.positions[seat]
                if pos.history.accepted != 1 << declarer or not pos.players[declarer].riichi:
                    raise ParseError("立直状态不符")
                scores = events[0]["scores"].copy()
                scores[declarer] -= 1000
                if pos.scores != scores or pos.sticks != events[0]["kyotaku"] + 1:
                    raise ParseError("立直棒结算不符")
                if not TurnView.from_position(pos).post_riichi_choice or any(
                    isinstance(a, Action) and a.action_type == ActionType.TSUMO for a in pos.actions
                ):
                    counts["no_choice"] += 1
                    break
            except ParseError as error:
                counts["invalid_prefix"] += 1
                counts[f"error/{error}"] += 1
                break
            counts["scenarios"] += 1
            yield Scenario(index, seat, declarer, wall_seed, match)
            break


def _wall(events: list[dict], seed: int) -> list[int]:
    # RiichiEnv 0.4.12 以庄家起顺序发三轮四张，再各发一张。
    # 正常摸牌从 52 向后，岭上从 135 向前，表指示牌依次为 131、129……
    start = events[0]
    known = {131: start["dora_marker"]}
    for offset in range(4):
        hand = start["tehais"][(start["oya"] + offset) % 4]
        if len(hand) != 13:
            raise ParseError("配牌张数不符")
        for i, tile in enumerate(hand):
            slot = i // 4 * 16 + offset * 4 + i % 4 if i < 12 else 48 + offset
            known[slot] = tile
    live, rinshan, marker = 52, 135, 129
    after_kan = False
    for event in events[1:]:
        kind = event["type"]
        if kind in KANS:
            after_kan = True
        elif kind == "dora":
            known[marker] = event["dora_marker"]
            marker -= 2
        elif kind == "tsumo":
            if after_kan:
                known[rinshan] = event["pai"]
                rinshan -= 1
                after_kan = False
            else:
                known[live] = event["pai"]
                live += 1

    ids = defaultdict(list)
    for uid in range(136):
        ids[tid_to_mjai(uid)].append(uid)
    wall = [-1] * 136
    for slot, tile in known.items():
        if not ids[tile]:
            raise ParseError("配牌或摸牌重复超限")
        wall[slot] = ids[tile].pop()
    remaining = [uid for group in ids.values() for uid in group]
    random.Random(seed).shuffle(remaining)
    return [uid if uid >= 0 else remaining.pop() for uid in wall]


def _meld_key(event: dict) -> tuple:
    kind = event["type"]
    return kind, event["actor"], None if kind == "ankan" else event["pai"], sorted(event["consumed"])


def _move(pos: Position, event: dict, declare: bool):
    if event["type"] == "dahai":
        for action in pos.discards:
            if (action.riichi == declare and tid_to_mjai(action.uid) == event["pai"]
                    and (action.uid == pos.draw) == event["tsumogiri"]):
                return action
        raise ParseError("弃牌或摸切不符")
    for action in pos.actions:
        if isinstance(action, Discard):
            continue
        native = json.loads(action.to_mjai())
        if native["type"] == event["type"] and _meld_key(native) == _meld_key(event):
            return action
    raise ParseError("鸣牌不符")


def restore(prefix: list[dict], seed: int) -> Match:
    """输入止于本家摸牌或吃碰，绝不传入该次弃牌或其后的牌谱。"""
    table = start_table(prefix[0])
    match = Match(seed=seed, kyoku=table.kyoku, honba=table.honba, sticks=table.sticks,
                  scores=list(table.scores), wall=_wall(prefix, seed), rule=GameRule.default_tenhou())
    if Table.from_position(next(iter(match.positions.values()))) != table:
        raise ParseError("开局场况不符")
    moves = [e for e in prefix if e["type"] in CALLS | KANS | {"reach", "dahai"}]
    cursor = 0
    while True:
        choices = {}
        for seat, pos in match.positions.items():
            passing = next((a for a in pos.actions if isinstance(a, Action)
                            and a.action_type == ActionType.PASS), None)
            if passing is not None:
                choices[seat] = passing
        if cursor == len(moves) and not choices:
            break
        if cursor < len(moves):
            event = moves[cursor]
            # 未鸣牌时也要提交所有响应者的 PASS，让引擎更新同巡振听。
            if not choices or event["type"] in CALLS:
                declare = event["type"] == "reach"
                if declare:
                    cursor += 1
                    if (cursor >= len(moves) or moves[cursor]["type"] != "dahai"
                            or moves[cursor]["actor"] != event["actor"]):
                        raise ParseError("缺少宣言牌")
                    event = moves[cursor]
                seat = event["actor"]
                if seat not in match.positions:
                    raise ParseError("行动顺序不符")
                choices[seat] = _move(match.positions[seat], event, declare)
                cursor += 1
        for seat, action in choices.items():
            match.prefix[seat].extend(match.observations[seat].events)
            if isinstance(action, Discard) and action.riichi:
                match.prefix[seat].append({"type": "reach", "actor": seat})
        if match.step(choices) is not None:
            raise ParseError("回放提前结束")

    # 严格核对引擎自动生成的摸牌、鸣牌来源、立直成立与翻宝牌顺序。
    actual = match.env.mjai_log[1:]
    if len(actual) != len(prefix):
        raise ParseError("事件数量不符")
    if (actual[0]["dora_marker"] != prefix[0]["dora_marker"]
            or list(map(sorted, actual[0]["tehais"])) != list(map(sorted, prefix[0]["tehais"]))):
        raise ParseError("配牌或初始指示牌不符")
    for source, replayed in zip(prefix[1:], actual[1:], strict=True):
        for key in ("type", "actor", "target", "pai", "tsumogiri", "dora_marker"):
            if key in source and source[key] != replayed.get(key):
                raise ParseError(f"事件字段不符/{key}")
    return match
