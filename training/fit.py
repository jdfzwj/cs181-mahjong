"""用凤凰卓完整半庄拟合逐家威胁、局末结算分布和最终顺位。

按牌谱指纹划分训练、验证和测试集。权重、数据清单和离线诊断写入 data/。
支持本地分片和 Hugging Face 流式读取，无需 Torch。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np

from decision.events import EventModel, EventTable
from decision.model import VERSION, feature_schema, open_model
from decision.threat import SEAT_FEATURES
from replay.defense import samples_from_game
from replay.houou import REPO, REVISION, GameLog, select_games

from .logistic import scores, select

SEAT_COLUMNS = len(SEAT_FEATURES)


def collect(games: list[GameLog], workers: int, name: str) -> dict:
    x = {key: [] for key in ("threat", "tenpai", "rank", "events", "amounts")}
    stats = Counter()
    table = EventTable() if name == "train" else None
    sources = Counter(game.source for game in games)

    def read(results):
        for i, sample in enumerate(results, 1):
            stats.update(sample.stats)
            x["tenpai"].append(sample.tenpai)
            x["rank"].append(sample.rank)
            t = sample.threat
            if table is None:
                x["threat"].append(t)
                x["events"].extend(sample.events)
            else:
                # 条件荣和仅用听牌行拟合。其余候选只累加基线频数。
                riichi = t[:, SEAT_COLUMNS] == 1
                stats.update(candidates=len(t), ron=int(t[:, -1].sum()), riichi=int(riichi.sum()),
                             riichi_ron=int(t[riichi, -1].sum()), events=len(sample.events),
                             terminal=sum(soon for _, _, soon in sample.events))
                x["threat"].append(t[t[:, -2] == 1][:, [*range(t.shape[1] - 2), -1]])
                for row in sample.events:
                    table.record(*row)
                for amount in sample.amounts:
                    table.record_ron(*amount)
            if i % 50 == 0 or i == len(games):
                print(f"{name} {i}/{len(games)} 场 · 有效选择 {stats['decisions']}", flush=True)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            read(executor.map(samples_from_game, games, chunksize=2))
    else:
        read(map(samples_from_game, games))
    for key in ("threat", "tenpai", "rank"):
        x[key] = np.concatenate(x.pop(key))
    return {
        **x, "stats": dict(stats), "sources": dict(sources), "table": table,
        "manifest": [(game.game_id, game.deal) for game in games],
    }


def calibration(y: np.ndarray, p: np.ndarray) -> list[dict]:
    edges = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01)
    out = []
    for lo, hi in pairwise(edges):
        mask = (p >= lo) & (p < hi)
        if np.any(mask):
            out.append({"lo": lo, "hi": min(1, hi), "n": int(mask.sum()),
                        "predicted": float(p[mask].mean()), "observed": float(y[mask].mean())})
    return out


def binary(y: np.ndarray, positive: np.ndarray, rate: float | None = None) -> dict:
    y = y.astype(int)
    m = scores(y, np.column_stack((1 - positive, positive)))
    if len(y):
        m.update(positives=int(y.sum()), calibration=calibration(y, positive))
    if rate is not None:
        m["base_rate"] = scores(y, np.broadcast_to([1 - rate, rate], (len(y), 2)))
    return m


def evaluate(data: dict, models: tuple, rate: dict, events: EventModel) -> dict:
    ready, ron, rank = models
    t, d, r = data["tenpai"], data["threat"], data["rank"]
    report = {key: data[key] for key in ("stats", "sources", "manifest")}
    report["tenpai_non_riichi"] = binary(t[:, -1], ready.predict(t[:, :-1])[:, 1], rate["tenpai"])
    in_riichi = d[:, SEAT_COLUMNS] == 1
    def positive(model, x):
        return np.concatenate([model.predict(x[i:i+65536])[:, 1] for i in range(0, len(x), 65536)])
    p = positive(ready, d[:, :SEAT_COLUMNS])
    p[in_riichi] = 1.0
    condition = positive(ron, d[:, :-2])
    can_ron = p * condition
    conditional_test = d[:, -2] == 1
    report["ron_given_tenpai"] = binary(d[conditional_test, -1], condition[conditional_test], rate["conditional"])
    report["ron_per_candidate"] = binary(d[:, -1], can_ron, rate["ron"])
    report["ron_vs_riichi"] = binary(d[in_riichi, -1], can_ron[in_riichi], rate["riichi"])
    report["ron_vs_non_riichi"] = binary(d[~in_riichi, -1], can_ron[~in_riichi], rate["other"])
    prob = rank.predict(r[:, :-1])
    y = r[:, -1].astype(int)
    rank_model = {**scores(y, prob), "rank_mae": float(np.abs(prob @ np.arange(4) - y).mean())}
    report["rank_model"] = rank_model
    report["rank_uniform"] = scores(y, np.full((len(y), 4), 0.25))
    report["rank_by_stage"] = {}
    for name, mask in (("east", r[:, :4].any(axis=1)), ("south", r[:, 4:8].any(axis=1)),
                       ("extension", r[:, 8] > 0)):
        report["rank_by_stage"][name] = scores(y[mask], prob[mask])
    outcome = [(soon, 1 - events.safe(key, True, 1)[0]) for key, _, soon in data["events"]]
    if outcome:
        target, predicted = map(np.asarray, zip(*outcome))
        report["terminal_before_next_discard"] = binary(target, predicted, rate["terminal"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, help="本地 Parquet 文件或分片目录")
    parser.add_argument("--train", type=int, default=300)
    parser.add_argument("--val", type=int, default=80)
    parser.add_argument("--test", type=int, default=80)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shards", type=int, default=1, help="在均匀分布的分片中分别取样")
    parser.add_argument("--l2", type=float, nargs="+", default=[0.001, 0.01, 0.05])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if min(args.train, args.val, args.test, args.workers, args.shards, *args.l2) <= 0:
        parser.error("样本量、工作进程数和正则强度必须为正")
    if args.report == args.model or any(p.exists() for p in (args.model, args.report)):
        parser.error("模型与报告需要两个尚未存在的路径")

    split_names = ("train", "val", "test")
    groups = select_games(args.train, args.val, args.test, path=args.parquet, shards=args.shards,
                          eligible=lambda game: not game.policy_validation)
    train, val, test = [collect(games, args.workers, key) for key, games in zip(split_names, groups, strict=True)]
    print("拟合顺位和逐家风险", flush=True)
    tenpai, fit_ready = select(train["tenpai"], val["tenpai"], 2, args.l2)
    conditional_train = train["threat"]
    t = val["threat"]
    conditional_val = t[t[:, -2] == 1][:, [*range(t.shape[1] - 2), -1]]
    ron, fit_ron = select(conditional_train, conditional_val, 2, args.l2)
    rank, fit_rank = select(train["rank"], val["rank"], 4, args.l2)

    events_data = train.pop("table").dump()
    events = EventModel(events_data)
    stats = train["stats"]
    rate = {
        "tenpai": float(train["tenpai"][:, -1].mean()),
        "conditional": float(conditional_train[:, -1].mean()), "ron": stats["ron"] / stats["candidates"],
        "riichi": stats["riichi_ron"] / stats["riichi"],
        "other": (stats["ron"] - stats["riichi_ron"]) / (stats["candidates"] - stats["riichi"]),
        "terminal": stats["terminal"] / stats["events"],
    }
    config = {"dataset": REPO, "revision": REVISION if args.parquet is None else None,
              "parquet": str(args.parquet) if args.parquet else None,
              "shards": args.shards, "splits": [args.train, args.val, args.test],
              "validation": "deal % 20 == 8"}
    report = {
        "config": config,
        "fit": {"tenpai": fit_ready, "ron": fit_ron, "rank": fit_rank},
        "train_stats": {key: train[key] for key in ("stats", "sources", "manifest")},
        "validation": evaluate(val, (tenpai, ron, rank), rate, events),
        "test": evaluate(test, (tenpai, ron, rank), rate, events),
    }
    artifact = {
        "version": VERSION, "features": feature_schema(), "training": config,
        "models": {"tenpai": tenpai.dump(), "ron": ron.dump(), "rank": rank.dump(), "events": events_data},
    }
    for path in (args.model, args.report):
        path.parent.mkdir(parents=True, exist_ok=True)
    with open_model(args.model, "xt") as stream:
        json.dump(artifact, stream, allow_nan=False, separators=(",", ":"))
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"权重 {args.model}\n报告 {args.report}", flush=True)
    for name, result in report["test"].items():
        if "brier" in result:
            print(name, result["n"], round(result["brier"], 6), round(result["log_loss"], 6))


if __name__ == "__main__":
    main()
