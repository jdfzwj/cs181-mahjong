"""只重训 ECHO 的鸣牌截断价值模型，并合并到已有完整权重。"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
import json
from pathlib import Path

import numpy as np

from decision.events import RESPONSE_VALUE_FEATURES
from decision.model import PlanningModel, open_model, schema_v7
from decision.predictors import load_predictor
from replay.tenhou import ParseError

from .extract import selection
from .samples import blocked_response_values_from_game
from .stream import measure, train


def extract(job):
    path, games = job
    rows, invalid = [], 0
    for game in games:
        try:
            sample, _ = blocked_response_values_from_game(game)
        except (ParseError, KeyError, ValueError):
            invalid += 1
            continue
        if len(sample):
            rows.append(sample)
    data = np.concatenate(rows) if rows else np.empty((0, len(RESPONSE_VALUE_FEATURES) + 1), dtype="f4")
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, response_value=data, meta=json.dumps({"games": len(games), "invalid": invalid}))
    temporary.replace(path)
    return {"games": len(games), "invalid": invalid, "blocked_rows": len(data)}


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=Path("data/houou-6k"))
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=100000)
    parser.add_argument("--val", type=int, default=4800)
    parser.add_argument("--holdout", type=int, default=4800)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=72)
    parser.add_argument("--block-size", type=int, default=250000)
    args = parser.parse_args()
    if min(args.train, args.val, args.holdout, args.workers, args.batch, args.rounds, args.block_size) < 1:
        parser.error("样本量、并行度、批量大小与训练轮数均须为正")
    with open_model(args.source_model, "rt") as stream:
        payload = json.load(stream)
    if payload.get("version") not in (6, 7):
        parser.error("来源权重必须是 ECHO v6 或 v7")
    PlanningModel.load(args.source_model)

    args.output.mkdir(parents=True, exist_ok=True)
    sample_dir = args.output / "samples"
    sample_dir.mkdir(exist_ok=True)
    jobs = argparse.Namespace(parquet=args.parquet, output=sample_dir, train=args.train,
                              val=args.val, holdout=args.holdout, batch=args.batch)
    counts = {part: {"games": 0, "invalid": 0, "blocked_rows": 0} for part in ("train", "val", "holdout")}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in batched(selection(jobs), args.workers * 2):
            list(pool.map(extract, batch))
            for path, _ in batch:
                part = path.name.split("-")[0]
                with np.load(path) as archive:
                    meta = json.loads(str(archive["meta"]))
                    counts[part]["games"] += meta["games"]
                    counts[part]["invalid"] += meta["invalid"]
                    counts[part]["blocked_rows"] += len(archive["response_value"])
            print("extracted", {part: values.copy() for part, values in counts.items()}, flush=True)

    parts = {name: sorted(sample_dir.glob(name + "-*.npz")) for name in counts}
    candidates = train(parts["train"], "response_value", None,
                       rounds=args.rounds, block_size=args.block_size)
    metrics = {name: measure(parts["val"], "response_value",
                             load_predictor(model, len(RESPONSE_VALUE_FEATURES)), None)
               for name, model in candidates.items()}
    selected = min(metrics, key=lambda name: metrics[name]["rmse"])
    holdout = measure(parts["holdout"], "response_value",
                      load_predictor(candidates[selected], len(RESPONSE_VALUE_FEATURES)), None)
    report = {"source_model": str(args.source_model), "counts": counts,
              "selected": selected, "validation": metrics, "holdout": holdout,
              "features": list(RESPONSE_VALUE_FEATURES),
              "training": {"rounds": args.rounds, "block_size": args.block_size}}
    save_json(args.output / "response-value-metrics.json", report)

    payload["version"] = 7
    payload["features"] = schema_v7()
    payload["models"]["response_value"] = candidates[selected]
    payload.setdefault("training", {})["response_value_refit"] = report
    checkpoint = args.output / "planning.json.gz"
    import gzip

    temporary = checkpoint.with_suffix(checkpoint.suffix + ".partial")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    temporary.replace(checkpoint)
    PlanningModel.load(checkpoint)
    print("selected", selected, metrics[selected], "holdout", holdout, "checkpoint", checkpoint, flush=True)


if __name__ == "__main__":
    main()
