"""从天凤半庄生成并冻结单家立直后的评估接管点。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from riichienv import Action, ActionType

from decision.state import TurnView
from replay.houou import GameLog, REPO, REVISION, select_games
from replay.restore import restore
from replay.settlement import settle_hand, start_table
from replay.tenhou import ParseError, iter_hands
from replay.validation import VERSION
from simulator import Match


@dataclass
class Scenario:
    index: int
    seat: int
    declarer: int
    seed: int
    match: Match

    def descriptor(self) -> dict:
        return {"hand": self.index, "seat": self.seat, "declarer": self.declarer, "wall_seed": self.seed}


def scenarios(game: GameLog, seed: int, counts: Counter) -> Iterator[Scenario]:
    """每小局最多一次，不按结算、手牌好坏或之后是否追立筛选。"""
    for index, events in enumerate(iter_hands(game.events)):
        counts["hands"] += 1
        first = next((i for i, e in enumerate(events) if e["type"] == "reach_accepted"), None)
        if first is None:
            counts["no_riichi"] += 1
            continue
        counts["with_riichi"] += 1
        key = f"{seed}/{game.deal}/{index}".encode()
        rng = random.Random(hashlib.blake2b(key, digest_size=16).digest())
        declarer = events[first]["actor"]
        seat = (declarer + rng.randint(1, 3)) % 4
        wall_seed = rng.getrandbits(63)
        for i in range(first + 1, len(events)):
            event = events[i]
            if event["type"] == "reach_accepted":
                counts["second_riichi"] += 1
                break
            if event["type"] in ("hora", "ryukyoku", "end_kyoku"):
                counts["ended_before_turn"] += 1
                break
            if event.get("actor") != seat or event["type"] not in ("tsumo", "chi", "pon"):
                continue
            try:
                match = restore(events[:i + 1], wall_seed)
                if set(match.positions) != {seat}:
                    raise ParseError("行动座位不符")
                pos = match.positions[seat]
                if pos.history.accepted != 1 << declarer or not pos.players[declarer].riichi:
                    raise ParseError("立直状态不符")
                scores = events[0]["scores"].copy()
                scores[declarer] -= 1000
                if pos.scores != scores or pos.sticks != events[0]["kyotaku"] + 1:
                    raise ParseError("立直棒结算不符")
                if not TurnView.from_position(pos).post_riichi_choice or any(
                    isinstance(a, Action) and a.action_type == ActionType.TSUMO for a in pos.actions
                ):
                    counts["no_choice"] += 1
                    break
            except ParseError as error:
                counts["invalid_prefix"] += 1
                counts[f"error/{error}"] += 1
                break
            counts["scenarios"] += 1
            yield Scenario(index, seat, declarer, wall_seed, match)
            break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--games", type=int, default=240)
    parser.add_argument("--shards", type=int, default=6)
    parser.add_argument("--seed", type=int, default=181)
    parser.add_argument("--exclude-report", type=Path, nargs="+", default=[],
                        help="排除旧版训练报告中所有已用半庄")
    parser.add_argument("--deals", type=Path, help="按已有场次清单重建验证集")
    args = parser.parse_args()
    if min(args.games, args.shards) < 1 or args.output.exists():
        parser.error("需要正数场次、分片数和新输出路径")
    expected = None
    if args.deals:
        expected = args.deals.read_text().splitlines()
        if args.exclude_report or len(expected) != args.games or len(set(expected)) != args.games:
            parser.error("场次清单须包含指定数量的不同半庄，并单独使用")
    wanted = set(expected or ())
    exclude = set()
    for path in args.exclude_report:
        report = json.loads(path.read_text(encoding="utf-8"))
        for part in ("train_stats", "validation", "test"):
            for game_id, fingerprint in report[part]["manifest"]:
                exclude.update((game_id, fingerprint))
    starts = {}
    counts, skipped = Counter(), Counter()

    def eligible(game: GameLog) -> bool:
        if not game.policy_validation or (wanted and game.deal not in wanted):
            return False
        stats = Counter()
        try:
            hands = list(iter_hands(game.events))
            tables = [start_table(hand[0]) for hand in hands]
            if not tables or tables[0].kyoku != 0 or tables[0].honba:
                raise ParseError("缺少东一局")
            for i, hand in enumerate(hands):
                settle_hand(hand, tables[i + 1] if i + 1 < len(tables) else None)
            items = [s.descriptor() for s in scenarios(game, args.seed, stats)]
        except (ParseError, ValueError, KeyError):
            skipped["invalid_game"] += 1
            return False
        if not items or stats["invalid_prefix"]:
            skipped["invalid_prefix" if stats["invalid_prefix"] else "no_scenario"] += 1
            return False
        starts[game.deal] = items
        counts.update(stats)
        return True

    _, games, _ = select_games(0, args.games, 0, path=args.parquet, shards=args.shards,
                               exclude=exclude, eligible=eligible)
    if expected is not None:
        selected = {g.deal: g for g in games}
        games = [selected[deal] for deal in expected]
    header = {
        "version": VERSION, "dataset": REPO, "revision": REVISION if not args.parquet else None,
        "games": len(games), "seed": args.seed, "shards": args.shards, "counts": counts,
        "excluded_reports": [p.name for p in args.exclude_report], "skipped_games": skipped,
        "sources": Counter(g.source for g in games),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "xt", encoding="utf-8") as stream:
        print(json.dumps(header), file=stream)
        for game in games:
            print(json.dumps({"game": asdict(game), "starts": starts[game.deal]}), file=stream)
    print(json.dumps(header, ensure_ascii=False))
    print(args.output)


if __name__ == "__main__":
    main()
