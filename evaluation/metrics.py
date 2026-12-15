"""不同对手、策略共用的半庄结算与决策耗时统计。"""

from __future__ import annotations

import numpy as np

from simulator import Match


def match_metrics(match: Match, hero_seat: int, times_ms: list[float]) -> dict:
    ranks = match.env.ranks()
    if (
        sorted(ranks) != [1, 2, 3, 4]
        or sum(match.scores) + 1000 * match.sticks != 100000
    ):
        raise RuntimeError(
            f"半庄结算异常 {hero_seat=} {ranks=} {match.scores=}"
        )
    if any(not hand.events for hand in match.hands):
        raise RuntimeError("对局记录缺少小局结算事件")
    wins = dealt = 0
    for hand in match.hands:
        hora = [event for event in hand.events if event["type"] == "hora"]
        wins += any(event["actor"] == hero_seat for event in hora)
        dealt += any(
            event["target"] == hero_seat and event["actor"] != hero_seat
            for event in hora
        )
    return {
        "hero_seat": hero_seat,
        "hands": len(match.hands),
        "scores": match.scores,
        "ranks": ranks,
        "hero_score": match.scores[hero_seat],
        "hero_rank": ranks[hero_seat],
        "wins": wins,
        "deal_ins": dealt,
        "decisions": len(times_ms),
        "p50_ms": float(np.percentile(times_ms, 50)) if times_ms else None,
        "p95_ms": float(np.percentile(times_ms, 95)) if times_ms else None,
    }


def summarize(rows: list[dict]) -> dict:
    """按半庄汇总顺位与得点，按小局汇总和牌、放铳。"""
    if not rows:
        raise ValueError("需要至少一个完整半庄")
    hands = sum(row["hands"] for row in rows)
    return {
        "hero_mean_rank": sum(row["hero_rank"] for row in rows) / len(rows),
        "hero_wins": sum(row["hero_rank"] == 1 for row in rows),
        "hero_mean_score": sum(row["hero_score"] for row in rows) / len(rows),
        "hero_deal_ins": sum(row["deal_ins"] for row in rows),
        "hero_hands": hands,
        "hero_fourth_rate": sum(row["hero_rank"] == 4 for row in rows) / len(rows),
        "hero_win_rate": sum(row["wins"] for row in rows) / hands,
        "hero_deal_in_rate": sum(row["deal_ins"] for row in rows) / hands,
    }
