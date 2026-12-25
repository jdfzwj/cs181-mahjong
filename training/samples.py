"""按同一场牌谱提取立直后的风险标签和完整半庄的顺位标签。

逐家听牌来自暗手。候选牌先按待牌集合筛选，再在引擎副本中询问是否可荣和，
把振听、有役和时点交给 RiichiEnv。引擎副本只用于离线标注。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import partial

import numpy as np
from riichienv import ActionType, HandEvaluator
from riichienv.convert import tid_to_mjai

from decision.events import context
from decision.actions import (ACTION_COLUMNS, TOP3_ACTION_COLUMNS, features as action_features,
                              labels as action_labels, top3_action_features)
from decision.leaf import LeafFeatures
from decision.state import TurnView
from decision.threat import DANGER_FEATURES, SEAT_FEATURES, ThreatFeatures
from decision.value import RANK_FEATURES, rank_features
from replay.houou import GameLog
from replay.settlement import RecordedHand, final_scores, settle_hand, start_table
from replay.tenhou import ParseError, iter_hands, replay_actions_before_events, replay_discards_before_events
from simulator.rules.tiles import Tile
from simulator.settlement import Payment, ranks


@dataclass
class Samples:
    """数组末列为监督标签，牌谱指纹及来源由训练入口另行记录。"""

    threat: np.ndarray
    tenpai: np.ndarray
    rank: np.ndarray
    events: list[tuple[tuple, Payment, bool]]
    amounts: list[tuple]
    stats: dict[str, int]
    leaves: list[tuple]
    actions: np.ndarray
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


def _capture(record: RecordedHand, last: dict[int, int], env, game, shown, _, index):
    view = TurnView.from_position(game)
    if not view.post_riichi_choice:
        return None
    features = ThreatFeatures(game)
    seats = [(game.player + offset) % 4 for offset in (1, 2, 3)]
    waits = {seat: _waits(env, seat) for seat in seats}
    ready = {seat: bool(waits[seat]) for seat in seats}
    tenpai = [(*features.seat(seat), ready[seat]) for seat in seats if not game.players[seat].riichi]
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
    # 非空表示实打立即放铳或同巡多家荣和，这些样本不进入存活条件分布。
    if actual:
        pay = [(
            seat == game.dealer,
            game.players[seat].riichi,
            amount,
            len(game.indicators),
            game.dealer == game.player,
            game.live_count / 70,
            game.kyoku / 8,
            (seat - game.player) % 4 / 3,
            len(game.players[seat].melds) / 4,
            game.scores[game.player] / 25000,
            game.scores[seat] / 25000,
        ) for seat, amount in record.winner_amounts if seat in actual]
        return threat, tenpai, None, pay, len(actual), len(missed), None
    outcome = record.payment(game, index)
    key = context(game, view.describe(shown), shown.riichi)
    sample = key, outcome, last[game.player] == index
    leaf = (LeafFeatures(view, features).row(shown), game.player,
            (record.result.scores[game.player] - game.scores[game.player]) / 1000,
            tuple(not game.players[s].riichi for s in seats))
    return threat, tenpai, sample, [], 0, 0, leaf


def samples_from_game(log: GameLog) -> Samples:
    stats = Counter(matches=1)
    leaves = []
    action_rows = []
    top3_action_rows = []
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
            if not record.deposits:
                # 全动作训练不依赖立直后的支付标签，仍然保留普通小局动作。
                try:
                    action_blocks, top3_blocks = _action_rows(hand)
                    action_rows.extend(action_blocks)
                    top3_action_rows.extend(top3_blocks)
                except (ParseError, ValueError, KeyError):
                    stats["invalid_action_hands"] += 1
                continue
            last = {event["actor"]: index for index, event in enumerate(hand) if event["type"] == "dahai"}
            try:
                collected = replay_discards_before_events(hand, partial(_capture, record, last), active_only=True)
            except (ParseError, ValueError, KeyError):
                stats["invalid_replay_hands"] += 1
                continue
            stats["decisions"] += len(collected)
            for x, t, row, pay, wins, missed, leaf in collected:
                threat.extend(x)
                offset = len(tenpai)
                tenpai.extend(t)
                if row is not None:
                    rows.append(row)
                    features, player, points, unknown = leaf
                    indices = iter(range(offset, len(tenpai)))
                    following = (h + 1) * 4 + player if h + 1 < len(hands) else -1
                    leaves.append((*features, *(next(indices) if u else -1 for u in unknown),
                                   points, following, 2.5 - final[player]))
                amounts.extend(pay)
                stats["observed_ron"] += wins
                stats["missed_observed_ron"] += missed
            try:
                action_blocks, top3_blocks = _action_rows(hand)
                action_rows.extend(action_blocks)
                top3_action_rows.extend(top3_blocks)
            except (ParseError, ValueError, KeyError):
                stats["invalid_action_hands"] += 1
    action_matrix = (np.concatenate(action_rows, axis=0)
                     if action_rows else np.empty((0, len(ACTION_COLUMNS) + 1), dtype=np.float32))
    top3_action_matrix = (np.concatenate(top3_action_rows, axis=0)
                          if top3_action_rows else np.empty((0, len(TOP3_ACTION_COLUMNS) + 1), dtype=np.float32))
    stats["action_rows"] = len(action_matrix)
    return Samples(
        np.asarray(threat, dtype=np.float32).reshape(-1, len(DANGER_FEATURES) + 2),
        np.asarray(tenpai, dtype=np.float32).reshape(-1, len(SEAT_FEATURES) + 1),
        np.asarray(rank_data, dtype=np.float32).reshape(-1, len(RANK_FEATURES) + 1),
        rows, amounts, dict(stats), leaves,
        action_matrix,
        top3_action_matrix,
    )


def _action_rows(hand: list[dict]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """回放一局并将每个公开动作窗口展平为候选行和一个选择标签。"""
    rows, top3_rows = [], []

    def collect(_, position, choices, shown, __):
        matrix = action_features(position, choices)
        top3_matrix = top3_action_features(position, choices)
        target = action_labels(choices, shown)
        return np.column_stack((matrix, target)), np.column_stack((top3_matrix, target))

    for block, top3_block in replay_actions_before_events(hand, collect):
        rows.append(block)
        top3_rows.append(top3_block)
    return rows, top3_rows
