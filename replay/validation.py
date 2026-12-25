"""冻结凤凰卓策略验证集。每行保留完整半庄及可复现的单家立直接管清单。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .houou import REPO, REVISION, GameLog, deal_key, select_games
from .settlement import settle_hand, start_table
from .takeover import scenarios
from .tenhou import ParseError, iter_hands

VERSION = 1


def load_validation(path: Path) -> tuple[dict, list[tuple[GameLog, list[dict]]]]:
    games, seen = [], set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if header["version"] != VERSION:
            raise ValueError("验证集版本不匹配")
        for line in stream:
            record = json.loads(line)
            game = GameLog(**record["game"])
            if (not game.policy_validation or game.deal in seen or game.deal != deal_key(game.events)
                    or not record["starts"]):
                raise ValueError(f"验证分区、指纹或接管清单异常 {game.game_id}")
            seen.add(game.deal)
            games.append((game, record["starts"]))
    if len(games) != header["games"] or sum(len(items) for _, items in games) != header["counts"]["scenarios"]:
        raise ValueError("验证集场次或接管点数量不符")
    return header, games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--games", type=int, default=240)
    parser.add_argument("--shards", type=int, default=6)
    parser.add_argument("--seed", type=int, default=181)
    parser.add_argument("--exclude-report", type=Path, nargs="+", default=[],
                        help="排除旧版 training.fit 报告中所有已用半庄")
    parser.add_argument("--deals", type=Path, help="按冻结的配牌指纹清单复现，逐行核对入选顺序")
    args = parser.parse_args()
    if min(args.games, args.shards) < 1 or args.output.exists():
        parser.error("需要正数场次、分片数和新输出路径")
    expected = None
    if args.deals:
        expected = args.deals.read_text().splitlines()
        if args.exclude_report or len(expected) != args.games or len(set(expected)) != args.games:
            parser.error("冻结清单须包含指定数量的独立指纹，不能同时指定旧版报告")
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
    if expected is not None and [g.deal for g in games] != expected:
        raise ValueError("入选指纹或顺序与冻结清单不同，请核对数据来源与分片")
    header = {
        "version": VERSION, "dataset": REPO, "revision": REVISION if not args.parquet else None,
        "games": len(games), "seed": args.seed, "shards": args.shards, "counts": counts,
        "excluded_reports": [p.name for p in args.exclude_report], "skipped_games": skipped,
        "sources": Counter(g.source for g in games),
    }
    if args.deals:
        header["deals_sha256"] = hashlib.sha256(args.deals.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "xt", encoding="utf-8") as stream:
        print(json.dumps(header), file=stream)
        for game in games:
            print(json.dumps({"game": asdict(game), "starts": starts[game.deal]}), file=stream)
    print(json.dumps(header, ensure_ascii=False))
    with args.output.open("rb") as stream:
        print(args.output, hashlib.file_digest(stream, "sha256").hexdigest())


if __name__ == "__main__":
    main()
