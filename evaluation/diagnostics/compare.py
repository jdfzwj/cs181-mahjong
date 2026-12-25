"""在同一批立直后弃牌上，比较两种策略与牌谱的 Top-1、Top-2 和 Top-3 一致率。

每次选择单独计数。前 k 个候选中有一个与实际弃牌及立直选择都相符，即算 Top-k 命中。
命令行按局况报告 DiscardPrior 和 Expectimax 各自的命中率及仅一方命中的次数。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from typing import Protocol

from decision.state import TurnView
from opponents.baselines import DiscardPrior
from opponents.heuristic import Expectimax
from replay.houou import iter_games
from replay.tenhou import Decision, read_mjai
from simulator import Discard

from ..metrics import tags


class Ranking(Protocol):
    def rank(self, view: TurnView) -> list[Discard]: ...


def compare(decisions: Iterable[Decision], left: Ranking, right: Ranking) -> dict[str, Counter]:
    """两边各提供 rank(view)，返回从最优到最差的弃牌及立直联合动作。"""
    groups = defaultdict(Counter)
    for decision in decisions:
        view = TurnView.from_position(decision.position)
        if not view.post_riichi_choice:
            continue
        a, b = left.rank(view), right.rank(view)
        hits = Counter(n=1)
        for k in (1, 2, 3):
            x, y = decision.shown in a[:k], decision.shown in b[:k]
            hits[f"left{k}"] = int(x)
            hits[f"right{k}"] = int(y)
            hits[f"only_left{k}"] = int(x and not y)
            hits[f"only_right{k}"] = int(y and not x)
        groups["全部"].update(hits)
        for axis, value in tags(view).items():
            groups[f"{axis}/{value}"].update(hits)
    return dict(groups)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, help="本地凤凰卓分片或目录")
    parser.add_argument("--split", choices=("train", "val", "holdout"), default="val")
    parser.add_argument("--limit", type=int, default=3, help="选定分区的半庄数上限")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit 必须为正数")

    def decisions():
        games = (game for game in iter_games(args.parquet) if game.split == args.split)
        for game in islice(games, args.limit):
            rows, failed = read_mjai(game.events, labels=False)
            print(f"{game.game_id} {game.split} 弃牌 {len(rows)} 失败局 {failed}")
            yield from rows

    groups = compare(decisions(), DiscardPrior(), Expectimax())
    if not groups:
        raise SystemExit("所选分区没有符合条件的立直后弃牌")
    print("分组\t次数\t先验 Top1/2/3\t前瞻 Top1/2/3\t仅先验命中 1/2/3\t仅前瞻命中 1/2/3")
    for name, counts in groups.items():
        n = counts["n"]
        rates, only = [], []
        for side in ("left", "right"):
            rates.append("/".join(format(counts[f"{side}{k}"] / n, ".1%") for k in (1, 2, 3)))
            only.append("/".join(str(counts[f"only_{side}{k}"]) for k in (1, 2, 3)))
        print(name, n, *rates, *only, sep="\t")


if __name__ == "__main__":
    main()
