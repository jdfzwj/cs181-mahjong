"""将对局记录汇总为半庄成绩、小局攻防表现和单场决策耗时分位数。

match_metrics 检查单场结算并计算耗时的 P50 和 P95。
summarize 按半庄统计平均顺位和四位率，按小局统计和牌率与放铳率。
同一局内多次面对立直也只计一次输赢，净得点从该局开始算到结算。
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from simulator import Match


def match_metrics(match: Match, hero_seat: int, times_ms: list[float],
                  post: list[dict | None], start_score: int) -> dict:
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
    triggered = []
    for hand, choice in zip(match.hands, post, strict=True):
        hora = [event for event in hand.events if event["type"] == "hora"]
        won = any(event["actor"] == hero_seat for event in hora)
        lost = any(
            event["target"] == hero_seat and event["actor"] != hero_seat
            for event in hora
        )
        wins += won
        dealt += lost
        if choice is not None:
            triggered.append({
                **choice, "win": won, "deal_in": lost,
                "net": hand.scores[hero_seat] - start_score,
            })
        start_score = hand.scores[hero_seat]
    return {
        "hero_seat": hero_seat,
        "hands": len(match.hands),
        "scores": match.scores,
        "ranks": ranks,
        "hero_score": match.scores[hero_seat],
        "hero_rank": ranks[hero_seat],
        "wins": wins,
        "deal_ins": dealt,
        "post_riichi_hands": triggered,
        "decisions": len(times_ms),
        "p50_ms": float(np.percentile(times_ms, 50)) if times_ms else None,
        "p95_ms": float(np.percentile(times_ms, 95)) if times_ms else None,
    }


def _outcomes(hands: list[dict]) -> dict:
    n = len(hands)
    return {
        "hands": n,
        "decisions": sum(hand["decisions"] for hand in hands),
        "win_rate": sum(hand["win"] for hand in hands) / n if n else None,
        "deal_in_rate": sum(hand["deal_in"] for hand in hands) / n if n else None,
        "mean_net": sum(hand["net"] for hand in hands) / n if n else None,
    }


def summarize(rows: list[dict]) -> dict:
    """按半庄汇总顺位与得点，按小局汇总和牌、放铳。"""
    if not rows:
        raise ValueError("需要至少一个完整半庄")
    hands = sum(row["hands"] for row in rows)
    post = [hand for row in rows for hand in row["post_riichi_hands"]]
    groups = defaultdict(lambda: defaultdict(list))
    for hand in post:
        for axis, value in hand["tags"].items():
            groups[axis][value].append(hand)
    return {
        "hero_mean_rank": sum(row["hero_rank"] for row in rows) / len(rows),
        "hero_wins": sum(row["hero_rank"] == 1 for row in rows),
        "hero_mean_score": sum(row["hero_score"] for row in rows) / len(rows),
        "hero_deal_ins": sum(row["deal_ins"] for row in rows),
        "hero_hands": hands,
        "hero_fourth_rate": sum(row["hero_rank"] == 4 for row in rows) / len(rows),
        "hero_win_rate": sum(row["wins"] for row in rows) / hands,
        "hero_deal_in_rate": sum(row["deal_ins"] for row in rows) / hands,
        "post_riichi": {
            **_outcomes(post),
            "trigger_rate": len(post) / hands,
            "groups": {
                axis: {value: _outcomes(items) for value, items in buckets.items()}
                for axis, buckets in groups.items()
            },
        },
    }
