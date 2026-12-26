"""把任意合法动作编码为只依赖公开信息的候选特征。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from riichienv import Action, ActionType, Meld, MeldType

from simulator import Discard, Position
from simulator.position import Group
from simulator.rules.tiles import Tile, counts_of, next_dora
from simulator.rules.shanten import shanten_with_melds

from .state import TurnView
from .threat import ThreatFeatures

ACTION_NAMES = (
    "discard", "riichi", "chi", "pon", "daiminkan", "ankan", "kakan",
    "ron", "tsumo", "pass", "kyushu_kyuhai", "kita",
)
LEGACY_ACTION_COLUMNS = (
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
ACTION_COLUMNS = (
    *LEGACY_ACTION_COLUMNS, *[f"post_hand_{i}" for i in range(34)],
    "distance_change", "ukeire_change", "drawn_discard", "post_melds", "pending_relative",
    *[f"safe_{i}" for i in range(1, 4)], *[f"suji_{i}" for i in range(1, 4)],
    *[f"opponent_open_{i}" for i in range(1, 4)],
    *[f"opponent_riichi_{i}" for i in range(1, 4)],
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
    removed = [choice.tile] if choice.action_type == ActionType.KAKAN else choice.consume_tiles
    for uid in removed:
        wanted = Tile(uid)
        tile = next((tile for tile in hand if tile.uid == uid), None)
        if tile is None:
            tile = next(tile for tile in hand if (tile.kind, tile.aka) == (wanted.kind, wanted.aka))
        hand.remove(tile)
    return hand


def post_action_melds(position: Position, choice: Discard | Action) -> int:
    count = len(position.players[position.player].melds)
    if isinstance(choice, Action) and choice.action_type in (
        ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN, ActionType.ANKAN,
    ):
        count += 1
    return count


def hand_shape(hand: list[Tile], melds: int, visible: list[int]) -> tuple[int, int, int]:
    counts = counts_of(hand)
    distance = shanten_with_melds(counts, melds)
    ukeire = types = 0
    for kind, seen in enumerate(visible):
        copies = 4 - seen
        if copies > 0 and counts[kind] < 4:
            counts[kind] += 1
            if shanten_with_melds(counts, melds) < distance:
                ukeire += copies
                types += 1
            counts[kind] -= 1
    return distance, ukeire, types


def call_discards(choice: Action, hand: list[Tile]) -> list[Tile]:
    """天凤食替限制下，吃或碰以后可打出的牌。"""
    kind = choice.tile // 4
    forbidden = {kind}
    if choice.action_type == ActionType.CHI:
        consumed = [uid // 4 for uid in choice.consume_tiles]
        if kind < min(consumed) and kind % 9 < 6:
            forbidden.add(kind + 3)
        if kind > max(consumed) and kind % 9 > 2:
            forbidden.add(kind - 3)
    return [tile for tile in hand if tile.kind not in forbidden]


def after_call(position: Position, choice: Action) -> Position:
    """吃碰成立后的本家可见状态。接下来只有弃牌，且须遵守食替限制。"""
    player, source = position.player, position.pending_actor
    if source is None or position.pending_tile is None:
        raise ValueError("吃碰动作缺少公开的来源座位或牌张")
    meld_type = MeldType.Chi if choice.action_type == ActionType.CHI else MeldType.Pon
    called = position.pending_tile
    name = action_name(choice)
    hand = post_action_hand(position, choice)
    players = position.players.copy()
    hero = players[player]
    consumed = hero.hand.copy()
    for tile in hand:
        consumed.remove(tile)
    tiles = [called, *consumed]
    meld = Meld(meld_type, [tile.uid for tile in tiles], True, from_who=source,
                called_tile=called.uid)
    players[player] = replace(hero, hand=hand, melds=[*hero.melds, Group(name, tiles, meld)])
    if players[source].river:
        other = players[source]
        players[source] = replace(other, river=[*other.river[:-1], replace(other.river[-1], called=True)])
    history, scores, sticks = position.history, position.scores, position.sticks
    if players[source].riichi and not history.accepted & (1 << source):
        history = history.advance([{"type": "reach_accepted", "actor": source}])
        scores = scores.copy()
        scores[source] -= 1000
        sticks += 1
    history = history.advance([{"type": name, "actor": player}])
    return replace(position, players=players, scores=scores, sticks=sticks, history=history,
                   actions=[Discard(tile.uid) for tile in call_discards(choice, hand)],
                   draw=None, pending_tile=None, pending_actor=None)


def post_action_shape(position: Position, choice: Discard | Action, *,
                      view: TurnView | None = None, hand: list[Tile] | None = None,
                      visible: list[int] | None = None) -> tuple[float, float, float, float]:
    if hand is None:
        hand = post_action_hand(position, choice)
    if len(hand) < 1:
        return 0., 0., 0., 0.
    if isinstance(choice, Discard):
        view = view or TurnView(position, position.player, [choice])
        candidate = view.describe(choice)
        return float(candidate.distance), candidate.ukeire / 20, sum(n > 0 for n in candidate.accept) / 10, 0.
    melds = post_action_melds(position, choice)
    if visible is None:
        visible = position.visible_counts()
    if choice.action_type in (ActionType.CHI, ActionType.PON):
        possible = call_discards(choice, hand)
        if possible:
            distance, ukeire, types = min(
                (hand_shape(hand[:i] + hand[i + 1:], melds, visible)
                 for i, tile in enumerate(hand) if tile in possible),
                key=lambda shape: (shape[0], -shape[1], -shape[2]),
            )
        else:
            distance, ukeire, types = hand_shape(hand, melds, visible)
    else:
        distance, ukeire, types = hand_shape(hand, melds, visible)
    opened = isinstance(choice, Action) and choice.action_type in (
        ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN,
    )
    return float(distance), ukeire / 20, types / 10, float(opened)


def features(position: Position, choices: list[Discard | Action] | None = None, *,
             legacy: bool = False) -> np.ndarray:
    """返回每个候选动作一行的特征，数组列顺序由 ACTION_COLUMNS 固定。"""
    choices = position.actions if choices is None else choices
    hero = position.players[position.player]
    hand = counts_of(hero.hand)
    threat = ThreatFeatures(position)
    visible = threat.visible
    view = TurnView(position, position.player, position.discards)
    seats = [(position.player + offset) % 4 for offset in (1, 2, 3)]
    before_distance = shanten_with_melds(hand, len(hero.melds))
    _, before_ukeire, _ = hand_shape(hero.hand, len(hero.melds), visible) if len(hero.hand) % 3 == 1 else (
        before_distance, 0, 0,
    )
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
        after = post_action_hand(position, choice)
        distance, ukeire, ukeire_types, post_open = post_action_shape(
            position, choice, view=view, hand=after, visible=visible,
        )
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
        if not legacy:
            candidate = Tile(tile) if kind >= 0 else position.pending_tile
            row.extend((
                *[count / 4 for count in counts_of(after)],
                (distance - before_distance) / 4, ukeire - before_ukeire / 20,
                isinstance(choice, Discard) and tile == position.draw,
                post_action_melds(position, choice) / 4,
                ((position.pending_actor - position.player) % 4 / 3
                 if position.pending_actor is not None else 0.),
                *(candidate is not None and threat.guaranteed_safe(seat, candidate) for seat in seats),
                *(candidate is not None and kind >= 0 and kind < 27 and any(
                    0 <= kind % 9 + offset < 9 and kind + offset in threat.discarded[seat]
                    for offset in (-3, 3)) for seat in seats),
                *(len(position.players[seat].melds) / 4 for seat in seats),
                *(position.players[seat].riichi for seat in seats),
            ))
        rows.append(row)
    columns = LEGACY_ACTION_COLUMNS if legacy else ACTION_COLUMNS
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(columns))


def labels(choices: list[Discard | Action], shown: Discard | Action) -> np.ndarray:
    """以动作的 MJAI/联合编码匹配牌谱实际动作。"""
    def key(choice):
        return ("discard", choice.uid, choice.riichi) if isinstance(choice, Discard) else choice.to_mjai()

    target = key(shown)
    return np.asarray([int(key(choice) == target) for choice in choices], dtype=np.int8)


def native_action_score(position: Position, action: Action) -> float:
    """为基线和旧权重提供原生动作的公开牌效评分。"""
    hero = position.players[position.player]
    hand = [tile.uid for tile in hero.hand]
    base = float(shanten_with_melds(hand, len(hero.melds)))
    after = post_action_hand(position, action)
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
    """保留每个动作的 Top3 公开特征，并追加状态、威胁和动作后牌效。"""
    choices = position.actions if choices is None else choices
    base = features(position, choices)
    top3 = np.zeros((len(choices), 448), dtype=np.float32)
    discards = [choice for choice in choices if isinstance(choice, Discard)]
    from opponents.top3 import features as top3_features, public_features

    view = TurnView(position, position.player, discards)
    public = public_features(view)
    top3[:, :len(public[0])] = public[0]
    if discards:
        encoded = top3_features(view, public=public)
        encoded_by_key = {(Tile(choice.uid).kind, Tile(choice.uid).aka, choice.riichi): row
                          for choice, row in zip(view.actions, encoded, strict=True)}
        for row, choice in zip(top3, choices, strict=True):
            if isinstance(choice, Discard):
                tile = Tile(choice.uid)
                row[:] = encoded_by_key[(tile.kind, tile.aka, choice.riichi)]
    return np.concatenate((top3, base), axis=1)
