"""同一留出局面上对照当局点数与半庄顺位目标，按局次和分差汇总动作分歧。

每个候选都使用相同的一层结算分布。报告的点数代价和顺位增益是模型估计，
只用于定位偏好差异，实战效果由完整半庄对照决定。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from decision.model import PlanningModel
from decision.planning import PlanningDiscard
from decision.state import TurnView
from replay.houou import iter_games
from replay.tenhou import read_mjai

from ..metrics import tags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--offset", type=int, default=0, help="测试分区起始序号")
    args = parser.parse_args()
    if args.games <= 0 or args.offset < 0 or args.output.exists():
        parser.error("场数需为正、偏移需非负、输出路径需尚未存在")
    model = PlanningModel.load(args.model)
    planners = (PlanningDiscard(model, objective="points"), PlanningDiscard(model, objective="rank"))
    groups = defaultdict(Counter)
    records = []
    failed = 0
    source = (log for log in iter_games(args.parquet) if log.split == "holdout")
    for log in islice(source, args.offset, args.offset + args.games):
        records.append(log.game_id)
        decisions, errors = read_mjai(log.events, labels=False)
        failed += errors
        for decision in decisions:
            view = TurnView.from_position(decision.position)
            if not view.post_riichi_choice:
                continue
            local, rank = [planner.plan(view, explain=True).actions for planner in planners]
            a, b = local[0], rank[0]
            by_local = {row.action: row for row in local}
            by_rank = {row.action: row for row in rank}
            for row in rank:
                if abs(sum(row.branches.values()) - 1) > 1e-9:
                    raise RuntimeError("机会节点的概率总和不为 1")
            counts = {"n": 1, "disagree": int(a.action != b.action),
                      "points_cost": a.value - by_local[b.action].value,
                      "rank_gain": b.value - by_rank[a.action].value,
                      "immediate_ron_change": b.deal_in - a.deal_in}
            groups["全部"].update(counts)
            for axis, value in tags(view).items():
                groups[f"{axis}/{value}"].update(counts)
    if not groups:
        raise ValueError("所选范围没有立直后局面")
    results = {}
    for key, count in groups.items():
        n, disagreements = count["n"], count["disagree"]
        results[key] = {
            "n": n, "different_actions": disagreements, "disagreement_rate": disagreements / n,
            "mean_points_cost_when_different": count["points_cost"] / disagreements if disagreements else None,
            "mean_rank_gain_when_different": count["rank_gain"] / disagreements if disagreements else None,
            "mean_ron_change_when_different": count["immediate_ron_change"] / disagreements if disagreements else None,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"test_games": records, "failed_hands": failed, "groups": results},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
    for key in ("全部", "局次/东一二", "局次/南三四", "局次/延长局"):
        if key in results:
            print(key, results[key])


if __name__ == "__main__":
    main()
