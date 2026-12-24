"""从本地 Parquet 分片或 Hugging Face 逐场读取天凤凤凰卓的四人有赤半庄。

iter_games 用首局配牌、宝牌指示牌和起始点数生成指纹，按指纹去重。
GameLog.split 用同一指纹固定划分训练、验证和测试集，比例约为 8∶1∶1。
直接运行本模块会回放指定数量的半庄，报告弃牌样本数和回放失败的小局数。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

REPO = "hhim8826/tenhou-houou-mjai"
REVISION = "f9a5a0dca2ce4a09d73749582694803c96b04b04"
COLUMNS = ["game_id", "source", "kyoku_first", "aka_flag", "events"]


@dataclass(frozen=True, slots=True)
class GameLog:
    game_id: str
    source: str
    deal: str
    events: str = field(repr=False)

    @property
    def split(self) -> str:
        bucket = int(self.deal, 16) % 10
        return "test" if bucket == 9 else "val" if bucket == 8 else "train"


def _rows(path: str | Path | None) -> Iterator[dict]:
    import pyarrow.parquet as pq

    if path:
        local = Path(path).expanduser()
        files = sorted(local.glob("*.parquet")) if local.is_dir() else [local]
        if not files:
            raise FileNotFoundError(f"{local} 中没有 Parquet 分片")
        streams = (file.open("rb") for file in files)
    else:
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        root = f"datasets/{REPO}@{REVISION}/data"
        files = sorted(f for f in fs.ls(root, detail=False) if f.endswith(".parquet"))
        if not files:
            raise FileNotFoundError(f"{root} 中没有 Parquet 分片")
        streams = (fs.open(f, "rb", block_size=2**20, cache_type="readahead") for f in files)

    for stream in streams:
        # 只读取需要的列。短实验常在分片中途退出，避免残留后台预取线程。
        with stream, pq.ParquetFile(stream, pre_buffer=False) as parquet:
            for batch in parquet.iter_batches(batch_size=32, columns=COLUMNS, use_threads=False):
                yield from batch.to_pylist()


def deal_key(events: str) -> str:
    """不同转换器的杠宝牌事件顺序会改变 game_id，首局配牌仍然一致。"""
    for line in events.split("\n", 2)[:2]:
        event = json.loads(line)
        if event["type"] == "start_kyoku":
            hands = [sorted(hand) for hand in event["tehais"]]
            if len(hands) != 4 or any(len(h) != 13 or "?" in h for h in hands):
                raise ValueError("首局配牌不完整")
            key = [hands, event["dora_marker"], event["scores"]]
            return hashlib.blake2b(json.dumps(key).encode(), digest_size=16).hexdigest()
    raise ValueError("牌谱缺少首局配牌")


def unique_games(rows: Iterable[dict]) -> Iterator[GameLog]:
    seen = set()
    for row in rows:
        if row["kyoku_first"] != 0 or not row["aka_flag"]:
            continue
        events = row["events"]
        key = deal_key(events)
        if key in seen:
            continue
        seen.add(key)
        yield GameLog(row["game_id"], row["source"], key, events)


def iter_games(path: str | Path | None = None) -> Iterator[GameLog]:
    """默认按分片顺序在线读取。可用本地文件、目录或 HOUOU_PARQUET 离线读取。"""
    yield from unique_games(_rows(path or os.getenv("HOUOU_PARQUET")))


def select_games(
    train: int, val: int = 8, test: int = 4,
    *, exclude: Iterable[str] = (), path: str | Path | None = None,
) -> tuple[list[GameLog], list[GameLog], list[GameLog]]:
    """按固定分区取样，扩充训练集时不挪用验证、测试牌谱。"""
    limits = {"train": train, "val": val, "test": test}
    if min(limits.values()) < 0 or not sum(limits.values()):
        raise ValueError("样本数必须非负且总数大于零")
    groups = {split: [] for split in limits}
    blocked = set(exclude)
    remaining = sum(limits.values())
    for game in iter_games(path):
        group = groups[game.split]
        if game.game_id in blocked or game.deal in blocked or len(group) == limits[game.split]:
            continue
        group.append(game)
        remaining -= 1
        if not remaining:
            return groups["train"], groups["val"], groups["test"]
    sizes = {split: len(group) for split, group in groups.items()}
    raise ValueError(f"各分区可用场数 {sizes}，需要 {limits}")


def main() -> None:
    from .tenhou import read_mjai

    parser = argparse.ArgumentParser(description="回放凤凰卓半庄，检查弃牌标签，不训练或写入权重")
    parser.add_argument("--parquet", type=Path, help="本地 Parquet 文件或分片目录")
    parser.add_argument("--limit", type=int, default=3, help="最多回放的半庄数")
    parser.add_argument("--labels", action="store_true", help="额外生成对手威胁监督标签")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit 必须为正数")
    games = total = errors = 0
    for record in islice(iter_games(args.parquet), args.limit):
        decisions, failed = read_mjai(record.events, labels=args.labels)
        games += 1
        total += len(decisions)
        errors += failed
        print(record.game_id, record.source, record.split, f"弃牌 {len(decisions)} 失败局 {failed}")
    print(f"半庄 {games} 弃牌 {total} 失败局 {errors}")
    if errors or not total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
