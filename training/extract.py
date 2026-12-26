"""分片回放真人半庄。只保存数值特征、监督标签及可追溯的分区清单。"""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from decision.actions import ACTION_COLUMNS, TOP3_ACTION_COLUMNS
from decision.leaf import BASE, EVENTS
from decision.payment import PAYMENT_COLUMNS
from replay.houou import REVISION, iter_games

from .samples import samples_from_game

PARTS = ("train", "val", "holdout")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def selection(args):
    used = set()
    limits = dict(zip(PARTS, (args.train, args.val, args.holdout), strict=True))
    files = sorted(args.parquet.glob("*.parquet"))
    found = Counter()
    for i, file in enumerate(files, 1):
        targets = {name: n * i // len(files) for name, n in limits.items()}
        groups = {name: [] for name in limits}
        for g in iter_games(file):
            part = g.split
            if g.deal in used or found[part] >= targets[part]:
                continue
            used.add(g.deal)
            found[part] += 1
            groups[part].append(g)
            if found == targets:
                break
        for part, logs in groups.items():
            for j, games in enumerate(batched(logs, args.batch)):
                name = f"{part}-{i:03d}-{j:04d}"
                yield args.output / f"{name}.npz", games
    if found != limits:
        raise ValueError(f"分区不足 {found}，目标 {limits}")


def extract(job):
    path, games = job
    manifest = [(g.deal, g.game_id, g.source) for g in games]
    stats = Counter()
    columns = {k: [] for k in ("tenpai", "rank", "danger", "leaf", "events", "pay", "top3_action")}
    t_offset = r_offset = 0
    action_group_offset = 0
    for g in games:
        sample = samples_from_game(g)
        stats.update(sample.stats)
        d = sample.threat
        stats.update(candidates=len(d), positive=int(d[:, -1].sum()))
        if path.name.startswith("train"):
            d = d[d[:, -2] == 1]
        columns["danger"].append(d)
        columns["tenpai"].append(sample.tenpai)
        columns["rank"].append(sample.rank)
        columns["pay"].extend(sample.amounts)
        top3_actions = sample.top3_actions.copy()
        if len(top3_actions):
            top3_actions[:, -2] += action_group_offset
            action_group_offset = int(top3_actions[:, -2].max()) + 1
        columns["top3_action"].append(top3_actions)
        for key, p, soon in sample.events:
            event = EVENTS.index(p.event)
            columns["events"].append((*key, event if soon else 0, event, p.receiver, p.repeats,
                                      *p.base, *p.honba, p.reaches, p.winners, p.payer))
        for row in sample.leaves:
            a, b, c, points, following, final = row[-6:]
            indices = [t_offset + j if j >= 0 else -1 for j in (a, b, c)]
            columns["leaf"].append((*row[:-6], *indices, points,
                                    following + r_offset if following >= 0 else -1, final))
        t_offset += len(sample.tenpai)
        r_offset += len(sample.rank)
    for k in ("tenpai", "rank", "danger", "top3_action"):
        columns[k] = np.concatenate(columns[k])
    for k, width, dtype in (("leaf", len(BASE) + 6, "f4"), ("events", 21, "i4"),
                            ("pay", len(PAYMENT_COLUMNS) + 1, "f4"),
                            ("top3_action", len(TOP3_ACTION_COLUMNS) + 2, "f4")):
        columns[k] = np.asarray(columns[k], dtype=dtype).reshape(-1, width)
    if len(columns["leaf"]) != len(columns["events"]):
        raise ValueError("结算和叶子行错位")
    meta = dict(games=manifest, stats=stats, counts={k: len(v) for k, v in columns.items()})
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f, **columns, meta=json.dumps(meta))
    temp.replace(path)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=Path("data/houou-6k"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    for name, n in zip(PARTS, (100000, 4800, 4800), strict=True):
        parser.add_argument("--" + name, type=int, default=n)
    args = parser.parse_args()
    if min(args.train, args.val, args.holdout, args.workers, args.batch) < 1:
        parser.error("场数、并行度和分批大小均须为正")
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(args.parquet.glob("*.parquet"))
    config = dict(version=7, revision=REVISION, inputs={p.name: digest(p) for p in files},
                  features={"leaf": BASE, "action": ACTION_COLUMNS,
                            "top3_action": TOP3_ACTION_COLUMNS,
                            "payment": PAYMENT_COLUMNS,
                            "action_group": "post-riichi windows, one positive candidate per observation",
                            "action_scope": "a seat remains active after the first opponent riichi through hand end"},
                  splits=[args.train, args.val, args.holdout], batch=args.batch)
    header = args.output / "config.json"
    text = json.dumps(config, indent=2)
    if header.exists() and header.read_text() != text:
        parser.error("缓存配置不同，请换目录")
    header.write_text(text)
    count = Counter()
    index = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in batched(selection(args), args.workers * 2):
            futures = {p: pool.submit(extract, (p, games)) for p, games in batch if not p.exists()}
            for p, games in batch:
                if p in futures:
                    meta = futures[p].result()
                else:
                    with np.load(p) as data:
                        meta = json.loads(str(data["meta"]))
                if [g.deal for g in games] != [r[0] for r in meta["games"]]:
                    raise ValueError(f"分片指纹不匹配 {p}")
                index[p.name] = meta
                count.update(meta["stats"])
                print(p.name, dict(count), flush=True)
    tmp = args.output / "manifest.tmp"
    tmp.write_text(json.dumps(index))
    tmp.replace(args.output / "manifest.json")


if __name__ == "__main__":
    main()
