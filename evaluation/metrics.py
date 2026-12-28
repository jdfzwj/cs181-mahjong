"""将对局记录汇总为半庄成绩、小局攻防表现和单场决策耗时分位数。

match_metrics 检查单场结算并计算耗时的 P50 和 P95。
summarize 按半庄统计平均顺位和四位率，按小局统计和牌率与放铳率。
同一局内多次面对立直也只计一次输赢，净得点从该局开始算到结算。
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from decision.state import TurnView
from riichienv import calculate_shanten
from simulator import Match


def match_metrics(match: Match, hero_seat: int, times_ms: list[float],
                  post: list[dict | None], start_score: int,
                  action_types: Counter[str] | None = None) -> dict:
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
        "action_types": dict(action_types or {}),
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


def deal_in_risk_calibration(hands: list[dict]) -> dict:
    """比较逐次弃牌风险累积后的预测放铳概率与该局实际是否放铳。"""
    rows = [hand for hand in hands if hand.get("risk_decisions", 0)]
    if not rows:
        return {"hands": 0, "predicted_rate": None, "observed_rate": None,
                "brier": None, "bins": []}
    predicted = np.asarray([1 - hand["risk_survival"] for hand in rows], dtype=float)
    observed = np.asarray([hand["deal_in"] for hand in rows], dtype=float)
    bins = []
    for low, high in zip((0, .05, .10, .20, .40, .60, .80),
                         (.05, .10, .20, .40, .60, .80, 1.01), strict=True):
        selected = (predicted >= low) & (predicted < high)
        if selected.any():
            bins.append({"low": low, "high": min(high, 1), "hands": int(selected.sum()),
                         "predicted": float(predicted[selected].mean()),
                         "observed": float(observed[selected].mean())})
    return {"hands": len(rows), "predicted_rate": float(predicted.mean()),
            "observed_rate": float(observed.mean()),
            "brier": float(np.mean((predicted - observed) ** 2)), "bins": bins}


def group_hands(hands: list[dict]) -> dict:
    """按首次接管时的公开场况汇总接管小局。"""
    groups = defaultdict(lambda: defaultdict(list))
    for hand in hands:
        for axis, value in hand["tags"].items():
            groups[axis][value].append(hand)
    return {
        axis: {value: _outcomes(items) for value, items in buckets.items()}
        for axis, buckets in groups.items()
    }


def summarize(rows: list[dict]) -> dict:
    """按半庄汇总顺位与得点，按小局汇总和牌、放铳。"""
    if not rows:
        raise ValueError("需要至少一个完整半庄")
    hands = sum(row["hands"] for row in rows)
    post = [hand for row in rows for hand in row["post_riichi_hands"]]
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
            "deal_in_risk_calibration": deal_in_risk_calibration(post),
            "groups": group_hands(post),
        },
    }


def tags(view: TurnView) -> dict[str, str]:
    game, seat = view.game, view.player
    scores = game.scores
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    gap = scores[seat] - max(score for i, score in enumerate(scores) if i != seat)
    threats = sum(who.riichi for i, who in enumerate(game.players) if i != seat)
    best = (min(view.describe(a).distance for a in view.actions)
            if view.actions else calculate_shanten([tile.uid for tile in game.players[seat].hand]))
    return {
        "局次": ("东一二", "东三四", "南一二", "南三四", "延长局")[min(game.kyoku // 2, 4)],
        "顺位": f"第{order.index(seat) + 1}",
        "分差": "领先" if gap >= 5000 else "落后" if gap <= -5000 else "胶着",
        "牌山": "后半" if game.live_count <= 35 else "前半",
        "本家已弃": "至少12张" if len(game.players[seat].river) >= 12 else "不足12张",
        "立直对手": f"{threats}家",
        "向听": "听牌" if best <= 0 else "一向听" if best == 1 else "两向听以上",
    }


def interval(values, weights, clusters):
    """对加权和与权重和一起做整簇自助抽样，得到均值的区间。"""
    _, ids = np.unique(clusters, return_inverse=True)
    mass = np.bincount(ids, weights)
    sums = np.bincount(ids, weights * values)
    rng = np.random.default_rng(181)
    means = []
    for _ in range(40):
        indices = rng.integers(len(mass), size=(100, len(mass)))
        means.extend(sums[indices].sum(1) / mass[indices].sum(1))
    return dict(delta=float(sums.sum() / mass.sum()), ci95=np.quantile(means, [.025, .975]).tolist())


def timing(times):
    return dict(decisions=len(times), p50_ms=float(np.median(times)) if times else None,
                p95_ms=float(np.percentile(times, 95)) if times else None,
                over_budget=sum(t > 100 for t in times))
