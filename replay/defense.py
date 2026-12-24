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

from decision.events import Payment, context
from decision.hanchan import RANK_FEATURES, ranks
from decision.state import TurnView
from decision.threat import DANGER_FEATURES, SEAT_FEATURES, ThreatFeatures
from riichi.tiles import Tile

from .houou import GameLog
from .settlement import RecordedHand, final_scores, settle_hand, start_table
from .tenhou import ParseError, iter_hands, replay_discards_before_events


@dataclass
class Samples:
    """数组末列为监督标签，牌谱指纹及来源由训练入口另行记录。"""

    threat: np.ndarray
    tenpai: np.ndarray
    rank: np.ndarray
    events: list[tuple[tuple, Payment, bool]]
    amounts: list[tuple[bool, bool, int]]
    stats: dict[str, int]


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
    seats = [seat for seat in range(4) if seat != game.player]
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
        pay = [(seat == game.dealer, game.players[seat].riichi, amount)
               for seat, amount in record.winner_amounts if seat in actual]
        return threat, tenpai, None, pay, len(actual), len(missed)
    outcome = record.payment(game, index)
    key = context(game, view.describe(shown), shown.riichi)
    sample = key, outcome, last[game.player] == index
    return threat, tenpai, sample, [], 0, 0


def samples_from_game(log: GameLog) -> Samples:
    stats = Counter(matches=1)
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
        for hand, record in zip(hands, settled, strict=True):
            stats["hands"] += 1
            rank_data.extend((*record.start.rank_features(seat), final[seat] - 1) for seat in range(4))
            last = {event["actor"]: index for index, event in enumerate(hand) if event["type"] == "dahai"}
            try:
                collected = replay_discards_before_events(hand, partial(_capture, record, last))
            except (ParseError, ValueError, KeyError):
                stats["invalid_replay_hands"] += 1
                continue
            stats["decisions"] += len(collected)
            for x, t, row, pay, wins, missed in collected:
                threat.extend(x)
                tenpai.extend(t)
                if row is not None:
                    rows.append(row)
                amounts.extend(pay)
                stats["observed_ron"] += wins
                stats["missed_observed_ron"] += missed
    return Samples(
        np.asarray(threat, dtype=np.float32).reshape(-1, len(DANGER_FEATURES) + 2),
        np.asarray(tenpai, dtype=np.float32).reshape(-1, len(SEAT_FEATURES) + 1),
        np.asarray(rank_data, dtype=np.float32).reshape(-1, len(RANK_FEATURES) + 1),
        rows, amounts, dict(stats),
    )
