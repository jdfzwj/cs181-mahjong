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
from decision.events import RESPONSE_FEATURES, RESPONSE_VALUE_FEATURES
from decision.leaf import FULL_FEATURES, EVENTS
from decision.payment import BASE_PAYMENT_COLUMNS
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
    path, games, cached, include_top3 = job
    manifest = [(g.deal, g.game_id, g.source) for g in games]
    stats = Counter()
    columns = {k: [] for k in ("tenpai", "rank", "danger", "leaf", "events", "pay", "top3_action",
                               "response", "response_value")}
    t_offset = r_offset = 0
    action_group_offset = 0
    if cached is not None and cached.is_file():
        with np.load(cached) as data:
            meta = json.loads(str(data["meta"]))
            matches = [g.deal for g in games] == [row[0] for row in meta["games"]]
            if matches:
                columns["danger"].append(data["danger"])
                for name in ("decisions", "observed_ron", "missed_observed_ron", "candidates",
                             "positive", "invalid_replay_hands"):
                    stats[name] = meta["stats"].get(name, 0)
            else:
                stats["danger_cache_miss"] += 1
                cached = None
    else:
        cached = None
    for g in games:
        sample = samples_from_game(g, include_threat=cached is None, include_top3=include_top3)
        stats.update(sample.stats)
        d = sample.threat
        stats.update(candidates=len(d), positive=int(d[:, -1].sum()))
        if path.name.startswith("train"):
            d = d[d[:, -2] == 1]
        if cached is None:
            columns["danger"].append(d)
        columns["tenpai"].append(sample.tenpai)
        columns["rank"].append(sample.rank)
        columns["response"].append(sample.response)
        columns["response_value"].append(sample.response_value)
        columns["pay"].extend(sample.amounts)
        top3_actions = sample.top3_actions.copy()
        if len(top3_actions):
            top3_actions[:, -2] += action_group_offset
            action_group_offset = int(top3_actions[:, -2].max()) + 1
        columns["top3_action"].append(top3_actions)
        for p, soon in sample.events:
            event = EVENTS.index(p.event)
            mask = p.winners
            if p.kind == "draw":
                mask = sum(1 << seat for seat, points in enumerate(p.base) if points > 0)
                if not mask and p.repeats:
                    mask = 15
            columns["events"].append((event if soon else 0, mask, p.payer, p.reaches))
        for row in sample.leaves:
            a, b, c, points, following, final = row[-6:]
            indices = [t_offset + j if j >= 0 else -1 for j in (a, b, c)]
            columns["leaf"].append((*row[:-6], *indices, points,
                                    following + r_offset if following >= 0 else -1, final))
        t_offset += len(sample.tenpai)
        r_offset += len(sample.rank)
    for k in ("tenpai", "rank", "danger", "top3_action", "response", "response_value"):
        columns[k] = np.concatenate(columns[k])
    for k, width, dtype in (("leaf", len(FULL_FEATURES) + 3, "f4"), ("events", 4, "i4"),
                            ("pay", len(BASE_PAYMENT_COLUMNS) + 1, "f4"),
                            ("top3_action", len(TOP3_ACTION_COLUMNS) + 2, "f4"),
                            ("response_value", len(RESPONSE_VALUE_FEATURES) + 1, "f4")):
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
    parser.add_argument("--reuse-danger", type=Path, help="复用同一分区、同一批次的候选可荣和标签")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--skip-top3", action="store_true", help="只提取 ECHO 所需样本")
    for name, n in zip(PARTS, (100000, 4800, 4800), strict=True):
        parser.add_argument("--" + name, type=int, default=n)
    args = parser.parse_args()
    if min(args.train, args.val, args.holdout, args.workers, args.batch) < 1:
        parser.error("场数、并行度和分批大小均须为正")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reuse_danger:
        prior = json.loads((args.reuse_danger / "config.json").read_text())
        if prior.get("version") != 15:
            parser.error("可荣和缓存须由相同的牌谱回放版本生成")
    files = sorted(args.parquet.glob("*.parquet"))
    config = dict(version=16, revision=REVISION, inputs={p.name: digest(p) for p in files},
                  features={"leaf": FULL_FEATURES, "action": ACTION_COLUMNS,
                            "top3_action": TOP3_ACTION_COLUMNS,
                            "payment": BASE_PAYMENT_COLUMNS,
                            "response": RESPONSE_FEATURES,
                            "response_value": RESPONSE_VALUE_FEATURES,
                            "action_group": "post-riichi windows, one positive candidate per observation",
                            "action_scope": "a seat remains active after the first opponent reach discard through hand end"},
                  splits=[args.train, args.val, args.holdout], batch=args.batch, top3=not args.skip_top3)
    header = args.output / "config.json"
    text = json.dumps(config, indent=2)
    if header.exists() and header.read_text() != text:
        parser.error("缓存配置不同，请换目录")
    header.write_text(text)
    count = Counter()
    index = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in batched(selection(args), args.workers * 2):
            futures = {}
            for p, games in batch:
                if p.exists():
                    continue
                cached = args.reuse_danger / p.name if args.reuse_danger else None
                futures[p] = pool.submit(extract, (p, games, cached, not args.skip_top3))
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
