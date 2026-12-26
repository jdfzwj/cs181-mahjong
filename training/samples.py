"""按同一场牌谱提取风险、完整动作和半庄价值标签。

逐家听牌来自暗手。候选牌先按待牌集合筛选，再在引擎副本中询问是否可荣和，
把振听、有役和时点交给 RiichiEnv。引擎副本只用于离线标注。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import partial

import numpy as np
from riichienv import Action, ActionType, HandEvaluator
from riichienv.convert import mjai_to_tid, tid_to_mjai

from decision.actions import TOP3_ACTION_COLUMNS, labels as action_labels, top3_action_features
from decision.leaf import LeafFeatures
from decision.payment import base_from_result, base_payment_features
from decision.state import TurnView
from decision.threat import DANGER_FEATURES, SEAT_FEATURES, ThreatFeatures
from decision.value import RANK_FEATURES, rank_features
from replay.houou import GameLog
from replay.settlement import RecordedHand, final_scores, settle_hand, start_table
from replay.tenhou import ParseError, iter_hands, replay_actions_before_events, replay_discards_before_events
from simulator import Discard
from simulator.rules.scoring import win_conditions
from simulator.rules.tiles import Tile
from simulator.settlement import Payment, ranks


@dataclass
class Samples:
    """数组末列为监督标签，牌谱指纹及来源由训练入口另行记录。"""

    threat: np.ndarray
    tenpai: np.ndarray
    rank: np.ndarray
    events: list[tuple[Payment, bool]]
    amounts: list[tuple]
    stats: dict[str, int]
    leaves: list[tuple]
    top3_actions: np.ndarray


def _waits(env, seat: int) -> set[int]:
    return set(HandEvaluator(env.hands[seat], env.melds[seat]).get_waits())


def _ron_seats(env, game, tile: Tile, candidates: list[int]) -> set[int]:
    if not candidates:
        return set()
    probe = env.clone()
    probe.apply_event({"type": "dahai", "actor": game.player,
                       "pai": tid_to_mjai(tile.uid), "tsumogiri": tile.uid == game.draw})
    return {
        seat for seat in candidates
        if any(a.action_type == ActionType.RON for a in probe.get_observation(seat).legal_actions())
    }


def _capture(record: RecordedHand, env, game, shown, _, index):
    view = TurnView.from_position(game)
    if not view.post_riichi_choice:
        return None
    features = ThreatFeatures(game)
    seats = [(game.player + offset) % 4 for offset in (1, 2, 3)]
    waits = {seat: _waits(env, seat) for seat in seats}
    ready = {seat: bool(waits[seat]) for seat in seats}
    # 荣和与赤牌、普通牌的区别只影响得点，两个分析动作仍然保留各自特征。
    tiles = {(tile.kind, tile.aka): tile for action in view.actions for tile in [Tile(action.uid)]}
    threat = []
    legal_by_tile = {}
    for key, tile in tiles.items():
        ron = _ron_seats(env, game, tile, [seat for seat in seats if tile.kind in waits[seat]])
        if any(features.guaranteed_safe(seat, tile) for seat in ron):
            raise ParseError("已弃牌种被引擎判为可荣和")
        legal_by_tile[key] = ron
        for seat in seats:
            if not features.guaranteed_safe(seat, tile):
                threat.append((*features.danger(seat, tile), ready[seat], seat in ron))
    win_seats = {winner for winner, target in record.winners if target == game.player and winner != target}
    drawn = Tile(shown.uid)
    actual = win_seats if record.closing_discard == index else set()
    missed = actual.difference(legal_by_tile[drawn.kind, drawn.aka])
    return threat, len(actual), len(missed)


def samples_from_game(log: GameLog, *, include_threat: bool = True) -> Samples:
    stats = Counter(matches=1)
    leaves = []
    top3_action_rows = []
    action_group_offset = 0
    threat, tenpai, rank_data, rows, amounts = [], [], [], [], []
    try:
        hands = list(iter_hands(log.events))
        if not hands:
            raise ParseError("半庄没有小局")
        starts = [start_table(hand[0]) for hand in hands]
        settled = [settle_hand(hand, starts[i + 1] if i + 1 < len(hands) else None)
                   for i, hand in enumerate(hands)]
    except (ParseError, KeyError, ValueError):
        stats["invalid_settlement_matches"] += 1
    else:
        final = ranks(final_scores(settled[-1]))
        for h, (hand, record) in enumerate(zip(hands, settled, strict=True)):
            stats["hands"] += 1
            rank_data.extend((*rank_features(record.start, seat), final[seat] - 1) for seat in range(4))
            try:
                (top3_blocks, payment_rows, action_tenpai,
                 action_leaves, action_events) = _action_rows(
                    hand, action_group_offset, len(tenpai), record, h, final, h + 1 < len(hands),
                )
                top3_action_rows.extend(top3_blocks)
                amounts.extend(payment_rows)
                tenpai.extend(action_tenpai)
                leaves.extend(action_leaves)
                rows.extend(action_events)
                action_group_offset += 4 * (len(hand) + 1)
            except (ParseError, ValueError, KeyError):
                stats["invalid_action_hands"] += 1
            if not record.deposits or not include_threat:
                continue
            try:
                collected = replay_discards_before_events(hand, partial(_capture, record), active_only=True)
            except (ParseError, ValueError, KeyError):
                stats["invalid_replay_hands"] += 1
                continue
            stats["decisions"] += len(collected)
            for x, wins, missed in collected:
                threat.extend(x)
                stats["observed_ron"] += wins
                stats["missed_observed_ron"] += missed
    top3_action_matrix = (np.concatenate(top3_action_rows, axis=0)
                          if top3_action_rows else np.empty((0, len(TOP3_ACTION_COLUMNS) + 2), dtype=np.float32))
    stats["action_rows"] = len(top3_action_matrix)
    stats["payment_rows"] = len(amounts)
    return Samples(
        np.asarray(threat, dtype=np.float32).reshape(-1, len(DANGER_FEATURES) + 2),
        np.asarray(tenpai, dtype=np.float32).reshape(-1, len(SEAT_FEATURES) + 1),
        np.asarray(rank_data, dtype=np.float32).reshape(-1, len(RANK_FEATURES) + 1),
        rows, amounts, dict(stats), leaves, top3_action_matrix,
    )


def _action_rows(hand: list[dict], group_offset: int, tenpai_offset: int,
                 record: RecordedHand, hand_index: int, final: tuple[int, ...],
                 has_following: bool):
    """回放一局并将每个公开动作窗口展平为候选行和一个选择标签。"""
    top3_rows, payments = [], []
    tenpai_rows, leaf_rows, event_rows, windows = [], [], [], []
    last_choice = {}

    def collect(env, position, choices, shown, event, index, active):
        if isinstance(shown, Action) and shown.action_type in (ActionType.RON, ActionType.TSUMO):
            payments.extend(_payment_samples(env, position, shown, event))
        if not active or len(choices) < 2:
            return None
        player = position.player
        last_choice[player] = index
        target = action_labels(choices, shown)
        group = np.full(len(choices), group_offset + 4 * index + player, dtype=np.int64)
        top3_matrix = top3_action_features(position, choices)
        terminal = isinstance(shown, Action) and shown.action_type in (
            ActionType.RON, ActionType.TSUMO, ActionType.KYUSHU_KYUHAI,
        )
        immediate = (isinstance(shown, Discard) and record.closing_discard == index
                     and any(target == player and winner != player for winner, target in record.winners))
        if not terminal and not immediate:
            threat = ThreatFeatures(position)
            unknown_indices = [-1, -1, -1]
            for relative, seat in enumerate((position.player + i) % 4 for i in (1, 2, 3)):
                if position.players[seat].riichi:
                    continue
                unknown_indices[relative] = tenpai_offset + len(tenpai_rows)
                tenpai_rows.append((*threat.seat(seat), bool(_waits(env, seat))))
            view = TurnView.from_position(position)
            leaf_features = LeafFeatures(view, threat)
            values = leaf_features.row(shown, full=True)
            next_hand = (hand_index + 1) * 4 + player if has_following else -1
            leaf_rows.append((*values, *unknown_indices,
                              (record.result.scores[position.player] - position.scores[position.player]) / 1000,
                              next_hand, 2.5 - final[position.player]))
            windows.append((player, index, record.payment(position, index)))
        return np.column_stack((top3_matrix, group, target))

    for block in replay_actions_before_events(hand, collect, active_only=True):
        top3_rows.append(block)
    event_rows.extend((payment, last_choice[seat] == index) for seat, index, payment in windows)
    return top3_rows, payments, tenpai_rows, leaf_rows, event_rows


def _payment_samples(env, position, shown: Action, event: dict) -> list[tuple]:
    """从真实和牌与里宝牌复算整组支付共享的基本点。"""
    winner = position.player
    tsumo = shown.action_type == ActionType.TSUMO
    tile = shown.tile if shown.tile is not None else position.draw
    if tile is None:
        return []
    dora = [marker.uid for marker in position.indicators]
    ura = [mjai_to_tid(marker) for marker in event.get("ura_markers", ())]
    known_tiles = env.hands[winner] if tsumo else [*env.hands[winner], tile]
    hand = HandEvaluator(known_tiles, env.melds[winner])
    conditions = win_conditions(position, tsumo=tsumo)
    result = hand.calc(tile, [*dora, *ura], conditions)
    if not result.is_win:
        return []
    dealer = winner == position.dealer
    base = base_from_result(result, tsumo=tsumo, dealer=dealer)
    payer = None if tsumo else event["target"]
    samples = [(*base_payment_features(position, winner, payer, candidate), base)
               for candidate in (None, Tile(tile))]
    if position.players[winner].riichi:
        public = hand.calc(tile, dora, conditions)
        if public.is_win:
            minimum = base_from_result(public, tsumo=tsumo, dealer=dealer)
            samples.append((*base_payment_features(position, winner, payer, Tile(tile), minimum), base))
    return samples
