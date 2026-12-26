"""把任意合法动作编码为只依赖公开信息的候选特征。"""

from __future__ import annotations

import numpy as np
from riichienv import Action, ActionType

from simulator import Discard, Position
from simulator.rules.tiles import Tile, counts_of, next_dora
from simulator.rules.shanten import shanten_with_melds

from .state import TurnView

ACTION_NAMES = (
    "discard", "riichi", "chi", "pon", "daiminkan", "ankan", "kakan",
    "ron", "tsumo", "pass", "kyushu_kyuhai", "kita",
)
ACTION_COLUMNS = (
    "live", "kyoku", "honba", "sticks", "dealer", "relative_seat", "score",
    "score_gap_1", "score_gap_2", "score_gap_3", "own_riichi", "riichi_count",
    "own_melds", "opponent_melds", "own_discards", "pending", "drawn",
    *[f"hand_{i}" for i in range(34)],
    *[f"visible_{i}" for i in range(34)],
    *[f"dora_{i}" for i in range(34)],
    *[f"type_{name}" for name in ACTION_NAMES],
    *[f"tile_{i}" for i in range(34)],
    *[f"consume_{i}" for i in range(34)],
    "tile_aka", "distance", "ukeire", "ukeire_types", "post_open",
    "post_distance", "post_ukeire", "post_ukeire_types", "is_response",
)
TOP3_ACTION_COLUMNS = (*[f"top3_{i}" for i in range(448)],
                       *[f"action_{name}" for name in ACTION_COLUMNS])


def action_name(choice: Discard | Action) -> str:
    if isinstance(choice, Discard):
        return "riichi" if choice.riichi else "discard"
    for name in ACTION_NAMES:
        if getattr(ActionType, name.upper()) == choice.action_type:
            return name
    raise ValueError(f"未支持的动作类型 {choice.action_type}")


def _tile_kind(uid: int | None) -> int:
    return Tile(uid).kind if uid is not None and uid >= 0 else -1


def _action_tiles(choice: Discard | Action) -> tuple[int, list[int], bool]:
    if isinstance(choice, Discard):
        return choice.uid, [], choice.riichi
    return choice.tile if choice.tile is not None else -1, choice.consume_tiles, False


def post_action_hand(position: Position, choice: Discard | Action) -> list[Tile]:
    hand = list(position.players[position.player].hand)
    if isinstance(choice, Discard):
        tile = next(tile for tile in hand if tile.uid == choice.uid)
        hand.remove(tile)
        return hand
    removed = set(choice.consume_tiles)
    if choice.action_type in (ActionType.ANKAN, ActionType.KAKAN) and choice.tile is not None:
        removed.add(choice.tile)
    for uid in removed:
        tile = next((tile for tile in hand if tile.uid == uid), None)
        if tile is not None:
            hand.remove(tile)
    return hand


def post_action_melds(position: Position, choice: Discard | Action) -> int:
    count = len(position.players[position.player].melds)
    if isinstance(choice, Action) and choice.action_type in (
        ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN, ActionType.ANKAN,
    ):
        count += 1
    return count


def post_action_shape(position: Position, choice: Discard | Action) -> tuple[float, float, float, float]:
    hand = post_action_hand(position, choice)
    if len(hand) < 1:
        return 0., 0., 0., 0.
    if isinstance(choice, Discard):
        view = TurnView(position, position.player, [choice])
        candidate = view.describe(choice)
        return float(candidate.distance), candidate.ukeire / 20, sum(n > 0 for n in candidate.accept) / 10, 0.
    melds = post_action_melds(position, choice)
    counts = counts_of(hand)
    distance = shanten_with_melds(counts, melds)
    remaining = [max(0, 4 - count) for count in position.visible_counts()]
    ukeire = types = 0
    for kind, copies in enumerate(remaining):
        if copies and counts[kind] < 4:
            trial = counts.copy()
            trial[kind] += 1
            if shanten_with_melds(trial, melds) < distance:
                ukeire += copies
                types += 1
    opened = isinstance(choice, Action) and choice.action_type in (
        ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN,
    )
    return float(distance), ukeire / 20, types / 10, float(opened)


def features(position: Position, choices: list[Discard | Action] | None = None) -> np.ndarray:
    """返回每个候选动作一行的特征，数组列顺序由 ACTION_COLUMNS 固定。"""
    choices = position.actions if choices is None else choices
    hero = position.players[position.player]
    hand = counts_of(hero.hand)
    visible = position.visible_counts()
    dora = [0] * 34
    for marker in position.indicators:
        dora[next_dora(marker.kind)] += 1
    ordered_scores = [position.scores[(position.player + i) % 4] for i in range(4)]
    gaps = [(ordered_scores[0] - score) / 10000 for score in ordered_scores[1:]]
    riichi_count = sum(who.riichi for i, who in enumerate(position.players) if i != position.player)
    opponent_melds = sum(len(who.melds) for i, who in enumerate(position.players) if i != position.player)
    pending = position.pending_tile.kind if position.pending_tile is not None else -1
    drawn = _tile_kind(position.draw)
    response = bool(pending >= 0)
    rows = []
    for choice in choices:
        tile, consumed, _ = _action_tiles(choice)
        kind = _tile_kind(tile)
        type_name = action_name(choice)
        type_bits = [int(type_name == name) for name in ACTION_NAMES]
        tile_bits = [int(kind == i) for i in range(34)]
        consume_counts = [0] * 34
        for uid in consumed:
            consume_counts[_tile_kind(uid)] += 1
        distance, ukeire, ukeire_types, post_open = post_action_shape(position, choice)
        post_distance, post_ukeire, post_types = distance, ukeire, ukeire_types
        row = [
            position.live_count / 70, position.kyoku / 8, min(position.honba, 10),
            min(position.sticks, 10), int(position.dealer == position.player),
            (position.player - position.dealer) % 4 / 3, ordered_scores[0] / 10000,
            *gaps, int(hero.riichi), riichi_count / 3, len(hero.melds) / 4,
            opponent_melds / 12, len(hero.river) / 18, int(response), int(drawn >= 0),
            *[count / 4 for count in hand], *[count / 4 for count in visible],
            *dora, *type_bits, *tile_bits, *[count / 4 for count in consume_counts],
            int(kind >= 0 and Tile(tile).aka), distance / 4, ukeire, ukeire_types,
            post_open, post_distance / 4, post_ukeire, post_types, int(response),
        ]
        if len(row) != len(ACTION_COLUMNS):
            raise RuntimeError(f"动作特征列数错误 {len(row)} != {len(ACTION_COLUMNS)}")
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def labels(choices: list[Discard | Action], shown: Discard | Action) -> np.ndarray:
    """以动作的 MJAI/联合编码匹配牌谱实际动作。"""
    def key(choice):
        return ("discard", choice.uid, choice.riichi) if isinstance(choice, Discard) else choice.to_mjai()

    target = key(shown)
    return np.asarray([int(key(choice) == target) for choice in choices], dtype=np.int8)


def native_action_score(position: Position, action: Action) -> float:
    """用公开牌效给未进入弃牌搜索的原生动作一个稳定的初始分数。

    这个分数只用于无动作模型时的回退以及把原生动作放进统一排序。训练好的
    全动作预测器会在调用方中叠加自己的分数。终局动作在策略入口中直接返回。
    """
    hero = position.players[position.player]
    hand = [tile.uid for tile in hero.hand]
    base = float(shanten_with_melds(hand, len(hero.melds)))
    consumed = list(action.consume_tiles)
    if action.action_type in (ActionType.ANKAN, ActionType.KAKAN) and action.tile is not None:
        consumed.append(action.tile)
    after = [uid for uid in hand if uid not in consumed]
    distance = float(shanten_with_melds(after, post_action_melds(position, action))) if after else base
    action_type = action.action_type
    if action_type == ActionType.PASS:
        return -0.25
    if action_type in (ActionType.RON, ActionType.TSUMO):
        return 2.0
    if action_type == ActionType.KYUSHU_KYUHAI:
        return 0.75
    if action_type in (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN):
        return -0.9 * distance + 0.35 * (distance < base) - 0.15 * (distance == base)
    if action_type in (ActionType.ANKAN, ActionType.KAKAN):
        return -0.9 * distance + 0.5 * (distance <= base)
    if action_type == ActionType.KITA:
        return 0.15
    return -base


def top3_action_features(position: Position,
                         choices: list[Discard | Action] | None = None) -> np.ndarray:
    """拼接队友 Top3 的 448 维弃牌表示和统一全动作表示。

    原 Top3 网络只为弃牌定义输入。鸣牌、杠和响应动作的 Top3 区域填零，
    由动作类型、消耗牌、动作后牌效及 ECHO 场况特征承担区分作用。
    """
    choices = position.actions if choices is None else choices
    base = features(position, choices)
    top3 = np.zeros((len(choices), 448), dtype=np.float32)
    discards = [choice for choice in choices if isinstance(choice, Discard)]
    if discards:
        from opponents.top3 import features as top3_features

        view = TurnView(position, position.player, discards)
        encoded = top3_features(view)
        encoded_by_key = {(Tile(choice.uid).kind, Tile(choice.uid).aka, choice.riichi): row
                          for choice, row in zip(view.actions, encoded, strict=True)}
        for row, choice in zip(top3, choices, strict=True):
            if isinstance(choice, Discard):
                tile = Tile(choice.uid)
                row[:] = encoded_by_key[(tile.kind, tile.aka, choice.riichi)]
    return np.concatenate((top3, base), axis=1)
