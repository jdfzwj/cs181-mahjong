"""复用交叉拟合标签，比较已有的叶子价值模型与新训练的半庄场况残差。"""

import argparse
import json
from pathlib import Path

from decision.leaf import LEGACY_FULL_FEATURES, FULL_FEATURES, V5_FULL_FEATURES, RankResidual
from decision.model import load_leaf_value, open_model, schema_v4, schema_v5, schema_v6, schema_v7
from decision.predictors import load_predictor
from decision.value import RANK_FEATURES

from .fit import save
from .stream import batch_rows, measure, read, train_trees


def residual_rows(paths, rank_folds):
    # 与 training.fit 生成下一局价值标签时使用相同的分片顺序和折。
    for index, path in enumerate(paths):
        x, y = read(path, "value")
        yield x, y - RankResidual.baseline(rank_folds[index % len(rank_folds)], x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="已有交叉拟合目标的训练特征目录")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="全动作 ECHO 权重，作为新旧叶子模型比较的基线")
    parser.add_argument("--fold-dir", type=Path, help="顺位交叉拟合权重目录，默认与基线权重同目录")
    parser.add_argument("--output", type=Path, required=True, help="保存选型报告及候选权重的目录")
    parser.add_argument("--rounds", type=int, default=36)
    parser.add_argument("--block-size", type=int, default=4000000)
    parser.add_argument("--max-leaf-nodes", type=int, default=15)
    parser.add_argument("--max-depth", type=int, default=5)
    args = parser.parse_args()
    if min(args.rounds, args.block_size, args.max_depth) < 1 or args.max_leaf_nodes < 2:
        parser.error("提升轮数、批大小与树深须为正，最大叶节点数至少为 2")
    if (args.output / "planning.json.gz").resolve() == args.checkpoint.resolve():
        parser.error("请为新权重指定不同的输出目录")

    with open_model(args.checkpoint, "rt") as stream:
        weight = json.load(stream)
    schemas = {4: (schema_v4, len(LEGACY_FULL_FEATURES)),
               5: (schema_v5, len(V5_FULL_FEATURES)),
               6: (schema_v6, len(FULL_FEATURES)), 7: (schema_v7, len(FULL_FEATURES))}
    if weight["version"] not in schemas or weight["features"] != schemas[weight["version"]][0]():
        parser.error("需要全动作 ECHO 权重")
    models = weight["models"]
    baseline = models["value"]
    with (args.input / "manifest.json").open() as stream:
        manifest = json.load(stream)
    config = json.loads((args.input / "config.json").read_text())
    if (config.get("version") == 15) != (weight["version"] in (6, 7)):
        parser.error("叶子分片与权重的特征版本不同")
    train, val, holdout = ([args.input / path for path in manifest if path.startswith(prefix + "-")]
                           for prefix in ("train", "val", "holdout"))
    if not train or not val or not holdout:
        parser.error("需要完整的训练、调参和留出分区")
    if any(not (args.input / "targets" / path.name).is_file() for path in train + val + holdout):
        parser.error("请先由 training.fit 生成交叉拟合目标")
    fold_dir = args.fold_dir or args.checkpoint.parent
    fold_paths = [fold_dir / f"rank-other-{fold}.json" for fold in range(2)]
    if any(not path.is_file() for path in fold_paths):
        parser.error("权重目录缺少 training.fit 生成的顺位模型交叉拟合权重")

    width = len(RANK_FEATURES)
    rank = load_predictor(models["rank"], width, 4)
    rank_folds = [load_predictor(json.loads(path.read_text())["model"], width, 4) for path in fold_paths]
    batches = batch_rows(residual_rows(train, rank_folds), args.block_size)
    tree_settings = dict(rounds=args.rounds, max_leaf_nodes=args.max_leaf_nodes, max_depth=args.max_depth)
    correction = train_trees(batches, "value_residual", None, **tree_settings)
    candidate = dict(kind="rank_residual", data=dict(correction=correction))
    baseline_name = "previous_residual" if baseline["kind"] == "rank_residual" else "direct"
    candidates = {baseline_name: baseline, "residual": candidate}
    width = schemas[weight["version"]][1]
    predictors = {name: load_leaf_value(payload, rank, width) for name, payload in candidates.items()}
    validation = {name: measure(val, "value", predictor, None) for name, predictor in predictors.items()}
    best = min(validation, key=lambda name: validation[name]["rmse"])
    print("validation", validation, flush=True)
    report = {"selected": best, "tree_settings": tree_settings, "validation": validation,
              "holdout": {name: measure(holdout, "value", predictor, None)
                          for name, predictor in predictors.items()}}
    models["value"] = candidates[best]
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "planning.json.gz", weight)
    save(args.output / "metrics.json", report)
    print("holdout", report["holdout"], flush=True)


if __name__ == "__main__":
    main()
