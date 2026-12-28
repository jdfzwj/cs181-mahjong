"""按对手是否立直校准候选牌危险度。仅用 ML 调参分区拟合和选型。"""

import argparse
import json
from pathlib import Path

import numpy as np

from decision.model import open_model, schema_v4, schema_v5, schema_v6, schema_v7
from decision.predictors import BinaryCalibration, load_predictor
from decision.threat import DANGER_FEATURES

from .fit import save
from .metrics import calibration, scores
from .stream import read

RIICHI = DANGER_FEATURES.index("riichi")


def predictions(paths, predictor):
    rows = []
    for path in paths:
        x, y = read(path, "ron")
        rows.append(np.column_stack((x[:, RIICHI], y, predictor.predict(x)[:, 1])))
    return np.concatenate(rows).T


def log_odds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def candidates(y, p):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    yield "raw", None
    if len(np.unique(y)) < 2:
        return
    sigmoid = LogisticRegression(C=1000).fit(log_odds(p)[:, None], y)
    knots = np.r_[0., 1 / (1 + np.exp(-np.linspace(-14, 14, 1025))), 1.]
    if sigmoid.coef_[0, 0] > 0:
        yield "sigmoid", (knots, sigmoid.predict_proba(log_odds(knots)[:, None])[:, 1])
    isotonic = IsotonicRegression(y_min=1e-6, y_max=1 - 1e-6, out_of_bounds="clip").fit(p, y)
    yield "isotonic", (isotonic.X_thresholds_, isotonic.y_thresholds_)


def measure(y, p):
    return scores(y.astype(int), np.column_stack((1 - p, p)))


def select(validation_fit, validation_select, base):
    curves, report = [], {}
    for group, name in enumerate(("non_riichi", "riichi")):
        fit_group, y, p = validation_fit
        select_group, y_check, p_check = validation_select
        train = fit_group == group
        check = select_group == group
        if not train.any() or not check.any():
            curves.append(None)
            report[name] = {"selected": "raw", "validation": {"raw": measure(y_check[check], p_check[check])}}
            continue
        methods = dict(candidates(y[train], p[train]))
        metrics = {name: measure(y_check[check], p_check[check] if curve is None else
                                 np.interp(p_check[check], *curve)) for name, curve in methods.items()}
        selected = min(metrics, key=lambda method: metrics[method]["log_loss"])
        curve = methods[selected]
        curves.append(None if curve is None else dict(knots=curve[0].tolist(), values=curve[1].tolist()))
        report[name] = {"selected": selected, "validation": metrics}
    payload = dict(kind="binary_calibration", data=dict(predictor=base, group_column=RIICHI, curves=curves))
    return payload, report


def holdout_report(holdout, model):
    group, y, p = holdout
    adjusted = model.probabilities(p, group)
    report = {}
    for name, mask in (("all", np.ones(len(y), dtype=bool)),
                       ("non_riichi", group == 0), ("riichi", group == 1)):
        report[name] = {method: {**measure(y[mask], prob[mask]),
                                 "calibration": calibration(y[mask], prob[mask])}
                        for method, prob in (("raw", p), ("selected", adjusted))}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="全动作训练特征分片目录")
    parser.add_argument("--checkpoint", type=Path, required=True, help="原始全动作 ECHO 权重")
    parser.add_argument("--output", type=Path, required=True, help="保存新权重及指标的目录")
    args = parser.parse_args()
    with open_model(args.checkpoint, "rt") as stream:
        weight = json.load(stream)
    schemas = {4: schema_v4, 5: schema_v5, 6: schema_v6, 7: schema_v7}
    if weight["version"] not in schemas or weight["features"] != schemas[weight["version"]]():
        parser.error("需要全动作 ECHO 权重")
    base = weight["models"]["ron"]
    if base["kind"] == "binary_calibration":
        parser.error("需要尚未校准的危险度权重")
    with (args.input / "manifest.json").open() as stream:
        manifest = json.load(stream)
    config = json.loads((args.input / "config.json").read_text())
    if (config.get("version") == 15) != (weight["version"] in (6, 7)):
        parser.error("危险度分片与权重的回放版本不同")
    val = sorted(args.input / key for key in manifest if key.startswith("val-"))
    hold = sorted(args.input / key for key in manifest if key.startswith("holdout-"))
    if len(val) < 2 or not hold:
        parser.error("需要至少两份 ML 调参分片和一份留出分片")
    if (args.output / "planning.json.gz").resolve() == args.checkpoint.resolve():
        parser.error("请为校准后的权重指定新的输出目录")

    predictor = load_predictor(base, len(DANGER_FEATURES), 2)
    val_fit = predictions(val[::2], predictor)
    print(f"校准拟合样本 {val_fit.shape[1]:,}", flush=True)
    val_select = predictions(val[1::2], predictor)
    print(f"校准选型样本 {val_select.shape[1]:,}", flush=True)
    calibrated, validation = select(val_fit, val_select, base)
    model = BinaryCalibration(predictor, RIICHI, calibrated["data"]["curves"], len(DANGER_FEATURES))
    holdout = holdout_report(predictions(hold, predictor), model)
    weight["models"]["ron"] = calibrated
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "planning.json.gz", weight)
    save(args.output / "metrics.json", dict(validation=validation, holdout=holdout))
    print({name: row["selected"] for name, row in validation.items()}, flush=True)


if __name__ == "__main__":
    main()
