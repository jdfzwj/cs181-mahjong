"""从分片训练风险、事件、顺位及截断价值。按整场交叉拟合，最后独立评估。"""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from decision.events import EventTable
from decision.actions import TOP3_ACTION_COLUMNS
from decision.payment import PAYMENT_COLUMNS, PAYMENT_VALUES
from decision.leaf import EVENTS
from decision.model import PlanningModel, schema_v3
from decision.predictors import load_predictor
from replay.houou import ml_split
from simulator.settlement import Payment

from .extract import PARTS, digest
from .stream import read, train, measure, targets

CLASSES = {"tenpai": 2, "rank": 4, "ron": 2, "action": 2, "top3_action": 2,
           "pay": len(PAYMENT_VALUES),
           "points": None, "value": None, "event": len(EVENTS)}


def save(path, obj):
    tmp = path.with_suffix(".partial")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(tmp, "wt", encoding="utf8") as stream:
        json.dump(obj, stream, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)


def distributions(paths):
    table = EventTable()
    for path in paths:
        with np.load(path) as data:
            counts = Counter(map(tuple, data["events"].tolist()))
            for row, count in counts.items():
                key = row[:6]
                event = EVENTS[row[7]]
                p = Payment(event if event in ("draw", "abort") else "win",
                            row[8], bool(row[9]), row[10:14], row[14:18], *row[18:])
                table.record(key, p, bool(row[6]), count)
            for pay in data["pay"].tolist():
                table.record_ron(*pay)
    return table.dump()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=36)
    parser.add_argument("--block-size", type=int, default=4000000)
    args = parser.parse_args()
    root, out = args.input, args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text())
    setup = dict(manifest=digest(root / "manifest.json"), source=json.loads((root / "config.json").read_text()),
                 rounds=args.rounds, block_size=args.block_size, features=schema_v3())
    if (out / "setup.json").exists() and json.loads((out / "setup.json").read_text()) != setup:
        parser.error("本次训练与已有缓存不同")
    save(out / "setup.json", setup)
    partitions = [[root / p for p in manifest if p.startswith(part + "-")] for part in PARTS]
    fit, val, holdout = partitions
    report = {"config": setup, "partitions": {}, "models": {}}
    seen = set()
    for part, paths in zip(PARTS, partitions, strict=True):
        stats, sources, counts = Counter(), Counter(), Counter()
        for path in paths:
            rec = manifest[path.name]
            stats.update(rec["stats"])
            counts.update(rec["counts"])
            for deal, _, source in rec["games"]:
                if deal in seen or ml_split(deal) != part:
                    raise RuntimeError(f"分区污染 {deal}")
                seen.add(deal)
                sources[source] += 1
        report["partitions"][part] = dict(stats=stats, sources=sources, rows=counts)
    models = {}

    def fit_one(paths, name, suffix=""):
        file = out / (name + suffix + ".json")
        if file.exists():
            return json.loads(file.read_text())
        classes = CLASSES[name]
        d = read(paths[0], name)[0].shape[1]
        candidates = train(paths, name, classes, rounds=args.rounds, block_size=args.block_size)
        metrics = {k: measure(val, name, load_predictor(m, d, classes), classes)
                   for k, m in candidates.items()}
        criterion = "log_loss" if classes else "rmse"
        best = min(metrics, key=lambda k: metrics[k][criterion])
        record = dict(model=candidates[best], columns=d, selected=best, validation=metrics)
        save(file, record)
        print(name, suffix, best, metrics[best][criterion], flush=True)
        return record

    def predict(name, result):
        return load_predictor(result["model"], result["columns"], CLASSES[name])

    def select(name):
        result = fit_one(fit, name)
        models[name] = result["model"]
        report["models"][name] = {k: v for k, v in result.items() if k != "model"}
        return predict(name, result)

    ready, rank = select("tenpai"), select("rank")
    for fold in range(2):
        # 每片都由互不重复的完整半庄构成。相邻批次分属不同折。
        other = fit[1-fold::2]
        pair = [predict(k, fit_one(other, k, f"-other-{fold}")) for k in ("tenpai", "rank")]
        for path in fit[fold::2]:
            targets(path, *pair)
        print("fold", fold, "targets", flush=True)
    for path in val + holdout:
        targets(path, ready, rank)
    for name in ("points", "value", "event", "ron", "action", "top3_action", "pay"):
        select(name)
    for name, classes in CLASSES.items():
        info = report["models"][name]
        pred = load_predictor(models[name], info["columns"], classes)
        info["holdout"] = measure(holdout, name, pred, classes)
    save(out / "metrics.json", report)
    models["events"] = distributions(fit)
    models["payment"] = dict(model=models["pay"], values=PAYMENT_VALUES,
                              columns=report["models"]["pay"]["columns"])
    save(out / "planning.json.gz", dict(version=3, training=setup, features=schema_v3(), models=models))
    save(out / "top3-action.json.gz", dict(version=1, features=TOP3_ACTION_COLUMNS,
                                            columns=report["models"]["top3_action"]["columns"],
                                            model=models["top3_action"]))
    PlanningModel.load(out / "planning.json.gz")
    print("权重和报告已保存", out, flush=True)


if __name__ == "__main__":
    main()
