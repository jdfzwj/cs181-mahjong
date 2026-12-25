"""训练安全通过当前弃牌后的价值与机会分支，按半庄种子隔离验证。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from decision.hand_features import FEATURES
from decision.model import open_model
from decision.predictors import load_predictor

from .counterfactual import CLASSES, METADATA
from .logistic import scores
from .model_selection import classification, errors, predict_batches, regression


def grouped_metrics(y, p, identifiers) -> dict:
    # 只在同一弃牌点比较不同动作，避免场况高低掩盖排序误差。
    keys, left, counts = np.unique(identifiers, axis=0, return_index=True, return_counts=True)
    if not len(keys):
        return {}
    losses, predicted, sampled = [], [], []
    for start, count in zip(left, counts, strict=True):
        truth = y[start:start + count]
        proposals = p[start:start + count]
        choice = truth[proposals.argmax()]
        losses.append(truth.max() - choice)
        predicted.append(choice)
        sampled.append(truth.mean())
    return {"scenarios": len(keys), "selected_mean": float(np.mean(predicted)),
            "uniform_mean": float(np.mean(sampled)), "clairvoyant_regret": float(np.mean(losses))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report == args.model or any(p.exists() for p in (args.model, args.report)):
        parser.error("模型和报告需为两个新路径")
    sources, batches, seen = [], [], set()
    for filename in args.input:
        with np.load(filename, allow_pickle=False) as data:
            if list(data["features"]) != list(FEATURES) or list(data["metadata"]) != list(METADATA):
                raise ValueError("特征与候选数据版本不兼容")
            sources.append(json.loads(str(data["config"])))
            deals = list(data["deals"])
            if seen.intersection(deals) or len(set(deals)) != len(deals):
                raise ValueError("反事实数据重复使用了同一半庄")
            batch = data["rows"]
            batch[:, 0] += len(seen)
            seen.update(deals)
            batches.append(batch)
    rows = np.concatenate(batches)
    bucket = rows[:, METADATA.index("split")]
    safe = rows[:, METADATA.index("immediate")] == 0
    train, val, test = [rows[(bucket == i) & safe] for i in range(3)]
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("训练、验证和测试分区都必须有样本，请增加反事实采集场数")
    x, xv, xt = (data[:, len(METADATA):] for data in (train, val, test))
    report, artifact = {}, {}
    all_samples = {"train": len(train), "val": len(val), "test": len(test), "immediate": int((~safe).sum())}
    for name in ("short", "outcome", "net", "value"):
        idx = METADATA.index(name)
        is_class = name in ("short", "outcome")
        classes = len(CLASSES) + (name == "short") if is_class else None
        if is_class:
            y, yv, yt = (data[:, idx].astype(int) for data in (train, val, test))
            payload, selection, alternatives = classification(x, y, xv, yv, classes)
        else:
            factor = 1000 if name == "net" else 1
            y, yv, yt = (data[:, idx] / factor for data in (train, val, test))
            payload, selection, alternatives = regression(x, y, xv, yv)
        report[name] = {**selection, "test": {}}
        for candidate, variant in alternatives.items():
            predictor = load_predictor(variant, len(FEATURES), classes)
            p = predict_batches(predictor, xt)
            report[name]["test"][candidate] = scores(yt, p) if is_class else {
                **errors(yt, p), "ranking": grouped_metrics(yt, p, test[:, :2]),
            }
        artifact[name] = payload
        print(name, selection["selected"], report[name]["test"][selection["selected"]], flush=True)

    for path in (args.model, args.report):
        path.parent.mkdir(parents=True, exist_ok=True)
    with open_model(args.model, "xt") as stream:
        json.dump({"version": 1, "features": FEATURES, "classes": CLASSES, "models": artifact, "sources": sources},
                  stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump({"sources": sources, "rows": all_samples, "metrics": report},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
