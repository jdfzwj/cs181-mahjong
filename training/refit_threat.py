"""在全动作 ECHO 权重上比较逐家荣和模型，单独报告末巡与多家立直误差。"""

import argparse
import json
from pathlib import Path

import numpy as np

from decision.model import PlanningModel, open_model, schema_v4, schema_v5, schema_v6, schema_v7
from decision.predictors import load_predictor
from decision.threat import DANGER_FEATURES

from .fit import save
from .metrics import calibration, scores
from .stream import batch_rows, read, train_trees

LIVE = DANGER_FEATURES.index("live")
RIICHI = DANGER_FEATURES.index("riichi")
OTHER_RIICHI = DANGER_FEATURES.index("riichi_opponents")


def training_rows(paths, stride):
    """每个分片都参与训练，在分片内按随机起点等间隔抽取候选弃牌。"""
    rng = np.random.default_rng(181)
    for path in paths:
        rows, labels = read(path, "ron")
        start = rng.integers(stride)
        yield rows[start::stride].copy(), labels[start::stride].copy()


def evaluate(paths, predictors, *, include_calibration=False):
    batches = []
    for path in paths:
        rows, y = read(path, "ron")
        riichi_count = rows[:, RIICHI] + rows[:, OTHER_RIICHI]
        batches.append(np.column_stack((
            rows[:, LIVE], rows[:, RIICHI], riichi_count, y,
            *(model.predict(rows)[:, 1] for model in predictors.values()),
        )))
    live, riichi, riichi_count, y, *estimates = np.concatenate(batches).T
    all_rows = np.ones(len(y), dtype=bool)
    masks = dict(all=all_rows, late=live <= 0.5, last_16_tiles=live <= np.float32(16 / 70),
                 riichi=riichi == 1, non_riichi=riichi == 0,
                 multiple_riichi=riichi_count >= 2,
                 late_multiple_riichi=(live <= 0.5) & (riichi_count >= 2))
    result = {}
    for group, mask in masks.items():
        labels = y[mask].astype(int)
        if not len(labels):
            continue
        result[group] = {}
        for name, estimate in zip(predictors, estimates, strict=True):
            p = estimate[mask]
            result[group][name] = {
                **scores(labels, np.column_stack((1 - p, p))),
                "predicted_rate": float(p.mean()), "observed_rate": float(labels.mean()),
            }
            if include_calibration and group == "all":
                result[group][name]["calibration"] = calibration(labels, p)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="按半庄分区的风险特征目录")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=4_000_000)
    parser.add_argument("--rounds", type=int, default=96)
    parser.add_argument("--max-leaf-nodes", type=int, default=63)
    parser.add_argument("--max-depth", type=int, default=10)
    args = parser.parse_args()
    if min(args.stride, args.block_size, args.rounds, args.max_depth) < 1 or args.max_leaf_nodes < 2:
        parser.error("采样步长、批大小、提升轮数和深度须为正，最大叶节点数须至少为 2")
    output = args.output / "planning.json.gz"
    if output.resolve() == args.checkpoint.resolve():
        parser.error("请为候选权重指定不同的输出目录")

    with open_model(args.checkpoint, "rt") as stream:
        weight = json.load(stream)
    schemas = {4: schema_v4, 5: schema_v5, 6: schema_v6, 7: schema_v7}
    if weight["version"] not in schemas or weight["features"] != schemas[weight["version"]]():
        parser.error("需要全动作 ECHO 权重")
    manifest = json.loads((args.input / "manifest.json").read_text())
    config = json.loads((args.input / "config.json").read_text())
    if (config.get("version") == 15) != (weight["version"] in (6, 7)):
        parser.error("危险度分片与权重的回放版本不同")
    train, val, holdout = ([args.input / path for path in manifest if path.startswith(part + "-")]
                           for part in ("train", "val", "holdout"))
    if not train or not val or not holdout:
        parser.error("需要完整的训练、调参和留出分区")

    base = weight["models"]["ron"]
    settings = dict(rounds=args.rounds, max_leaf_nodes=args.max_leaf_nodes, max_depth=args.max_depth)
    candidate = train_trees(batch_rows(training_rows(train, args.stride), args.block_size),
                            "ron", 2, **settings)
    predictors = {name: load_predictor(model, len(DANGER_FEATURES), 2)
                  for name, model in (("base", base), ("candidate", candidate))}
    validation = evaluate(val, predictors)
    selected = min(predictors, key=lambda name: validation["all"][name]["log_loss"])
    print("validation", validation["all"], "selected", selected, flush=True)
    holdout = evaluate(holdout, {"base": predictors["base"], selected: predictors[selected]},
                       include_calibration=True)
    for name, result in holdout["all"].items():
        print("holdout", name, {key: value for key, value in result.items() if key != "calibration"}, flush=True)

    # 保留完整的候选权重，便于配对对局单独验证危险度模型的影响。
    weight["models"]["ron"] = candidate
    args.output.mkdir(parents=True, exist_ok=True)
    save(output, weight)
    PlanningModel.load(output)
    save(args.output / "metrics.json", dict(
        selected=selected, training_rows=sum(candidate["data"]["counts"]),
        stride=args.stride, block_size=args.block_size, tree_settings=settings,
        validation=validation, holdout=holdout,
    ))


if __name__ == "__main__":
    main()
