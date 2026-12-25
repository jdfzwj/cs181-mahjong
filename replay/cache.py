"""并行缓存各个凤凰卓分片的前若干场半庄，供多个训练和验证任务复用。"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .houou import REVISION, _file_rows, _files, unique_games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-shard", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.workers, args.per_shard) < 1:
        parser.error("每片场数和进程数必须为正")
    files, opener = _files(None)
    args.output.mkdir(parents=True, exist_ok=True)

    def cache(file: str):
        dest = args.output / Path(file).name
        if dest.exists():
            meta = pq.read_metadata(dest)
            if meta.num_rows != args.per_shard or meta.metadata.get(b"revision") != REVISION.encode():
                raise ValueError(f"已有分片与目标配置不同 {dest}")
            return
        tmp = dest.with_suffix(".partial")
        for attempt in range(4):
            try:
                rows = unique_games(_file_rows([file], opener))
                try:
                    with pa.OSFile(str(tmp), "wb") as sink:
                        schema = pa.schema([("game_id", pa.string()), ("source", pa.string()),
                                            ("kyoku_first", pa.int8()), ("aka_flag", pa.bool_()),
                                            ("events", pa.string())], metadata={"revision": REVISION})
                        with pq.ParquetWriter(sink, schema, compression="zstd") as writer:
                            for start in range(0, args.per_shard, 128):
                                size = min(args.per_shard - start, 128)
                                chunk = [dict(game_id=g.game_id, source=g.source, kyoku_first=0,
                                              aka_flag=True, events=g.events) for g in islice(rows, size)]
                                if len(chunk) != size:
                                    raise ValueError(f"分片场数不足 {file}")
                                writer.write_table(pa.Table.from_pylist(chunk, schema=schema))
                finally:
                    rows.close()
                os.replace(tmp, dest)
                print(dest, dest.stat().st_size, flush=True)
                return
            except Exception as exc:
                if attempt == 3:
                    raise
                print(dest.name, exc, flush=True)
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(cache, files))


if __name__ == "__main__":
    main()
