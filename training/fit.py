"""从分片训练风险、事件、顺位及截断价值。按整场交叉拟合，最后独立评估。"""

import argparse
from collections import Counter
import gzip
import json
import shutil
from pathlib import Path

from decision.events import ROLES
from decision.payment import BASE_PAYMENT_COLUMNS, BASE_POINTS
from decision.leaf import EVENTS
from decision.model import PlanningModel, load_leaf_value, schema_v7
from decision.predictors import load_predictor
from replay.houou import ml_split

from .extract import PARTS, digest
from .event_study import _rows, calibrated_candidates
from .stream import blocks, read, train, train_trees, measure, payment_support, targets

CLASSES = {"tenpai": 2, "rank": 4, "ron": 2, "pay": len(BASE_POINTS),
           "points": None, "value": None, "event": len(EVENTS), "roles": len(ROLES),
           "response": 2, "reach": 16, "response_value": None}


def save(path, obj):
    tmp = path.with_suffix(".partial")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(tmp, "wt", encoding="utf8") as stream:
        json.dump(obj, stream, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=36)
    parser.add_argument("--block-size", type=int, default=4000000)
    parser.add_argument("--top3", type=Path, default=Path("data/models/top3-70e11de.pt"))
    parser.add_argument("--top3-action-epochs", type=int, default=3)
    parser.add_argument("--top3-action-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--reuse-ron", type=Path, help="同一训练和验证分区上已选定的危险度模型")
    args = parser.parse_args()
    root, out = args.input, args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text())
    source = json.loads((root / "config.json").read_text())
    if source.get("version") != 16:
        parser.error("v7 训练需要包含鸣牌截断价值的新回放分片")
    if args.top3_action_epochs > 0 and not source.get("top3"):
        parser.error("Top3 训练需要含动作候选的分片")
    setup = dict(manifest=digest(root / "manifest.json"), source=source,
                 rounds=args.rounds, block_size=args.block_size, features=schema_v7(),
                 reuse_ron=digest(args.reuse_ron) if args.reuse_ron else None,
                 top3=args.top3.name, top3_epochs=args.top3_action_epochs)
    if args.reuse_ron:
        prior_setup = args.reuse_ron.parent / "setup.json"
        if not prior_setup.is_file():
            parser.error("复用危险度权重需要同目录的 setup.json")
        previous = json.loads(prior_setup.read_text())
        if any(previous.get(key) != setup[key] for key in ("manifest", "features")):
            parser.error("危险度权重与当前回放或分区不同")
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
    support = payment_support(fit)
    if args.reuse_ron and not (out / "ron.json").exists():
        shutil.copyfile(args.reuse_ron, out / "ron.json")

    def fit_one(paths, name, suffix=""):
        file = out / (name + suffix + ".json")
        if file.exists():
            return json.loads(file.read_text())
        classes = CLASSES[name]
        d = read(paths[0], name)[0].shape[1]
        model_block_size = min(args.block_size, 250000) if name in ("pay", "roles", "reach") else args.block_size
        candidates = train(paths, name, classes, rounds=args.rounds, block_size=model_block_size)
        selection = val
        if name == "event" and len(val) > 1:
            candidates.update(calibrated_candidates(candidates, *_rows(val[::2])))
            selection = val[1::2]
        metrics = {k: measure(selection, name, load_predictor(m, d, classes), classes,
                              support=support if name == "pay" else None)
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
    for name in ("points", "value", "event", "ron", "roles", "pay", "response", "response_value", "reach"):
        select(name)
    residual_file = out / "value-residual.json"
    if residual_file.exists():
        residual = json.loads(residual_file.read_text())
    else:
        correction = train_trees(blocks(fit, "residual", args.block_size), "value_residual", None,
                                 rounds=max(72, args.rounds), max_leaf_nodes=31, max_depth=8)
        residual = dict(kind="rank_residual", data=dict(correction=correction))
        save(residual_file, residual)
    value = report["models"]["value"]
    residual_metrics = measure(val, "value", load_leaf_value(residual, rank), None)
    if residual_metrics["rmse"] <= value["validation"][value["selected"]]["rmse"]:
        value["selected"] = "residual"
        models["value"] = residual
    value["validation"]["residual"] = residual_metrics
    for name, classes in CLASSES.items():
        info = report["models"][name]
        pred = (load_leaf_value(models[name], rank) if name == "value" else
                load_predictor(models[name], info["columns"], classes))
        info["holdout"] = measure(holdout, name, pred, classes, support=support if name == "pay" else None)
    values = [[point for point, keep in zip(BASE_POINTS, row, strict=True) if keep] for row in support]
    report["models"]["pay"]["supported"] = values
    models["payment"] = dict(model=models.pop("pay"), values=BASE_POINTS, supported=values,
                             columns=len(BASE_PAYMENT_COLUMNS))
    save(out / "planning.json.gz", dict(version=7, training=setup, features=schema_v7(), models=models))
    if args.top3_action_epochs > 0:
        from .top3_action import fit as fit_top3_action

        relu_path = out / "top3-action.json.gz"
        relu_metrics = out / "top3-action-metrics.json"
        if not (relu_path.exists() and relu_metrics.exists()):
            relu, results = fit_top3_action(
                fit, val, holdout, checkpoint=args.top3, epochs=args.top3_action_epochs,
                block_size=min(args.block_size, 100000),
                device=args.top3_action_device,
            )
            save(relu_path, relu)
            save(relu_metrics, results)
        report["models"]["top3_action"] = json.loads(relu_metrics.read_text())
    PlanningModel.load(out / "planning.json.gz")
    save(out / "metrics.json", report)
    print("权重和报告已保存", out, flush=True)


if __name__ == "__main__":
    main()
