"""研究事件分类器的 Log Loss、Brier Score 和概率校准差异。

默认只加载规划权重并检查其选中的事件模型。传入 ``--refit-event`` 时，
只使用已有分片重训事件 Logistic 和提升树，其他监督模型不会重新训练。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from decision.leaf import EVENTS
from decision.model import open_model
from decision.predictors import load_predictor

from .metrics import scores
from .stream import read, train


def _rows(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    values, labels = [], []
    for path in paths:
        x, y = read(path, "event")
        if len(x):
            values.append(x)
            labels.append(y)
    if not values:
        raise ValueError("事件分片没有有效样本")
    return np.concatenate(values), np.concatenate(labels).astype(int)


def _probability_temperature(probability: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probability, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    values = np.exp(logits)
    return values / values.sum(axis=1, keepdims=True)


def _fit_temperature(probability: np.ndarray, labels: np.ndarray) -> float:
    candidates = np.geomspace(0.35, 4.0, 160)
    losses = [scores(labels, _probability_temperature(probability, value))["log_loss"]
              for value in candidates]
    return float(candidates[int(np.argmin(losses))])


def _fit_blend(logistic: np.ndarray, hist: np.ndarray, labels: np.ndarray) -> float:
    candidates = np.linspace(0.0, 1.0, 101)
    losses = [scores(labels, (1.0 - value) * logistic + value * hist)["log_loss"]
              for value in candidates]
    return float(candidates[int(np.argmin(losses))])


def calibrated_candidates(candidates, fit_x, fit_y):
    """已有预测器上拟合两个标量，输出与在线加载格式一致的候选。"""
    width = fit_x.shape[1]
    logistic, hist = (load_predictor(candidates[name], width, len(EVENTS)).predict(fit_x)
                      for name in ("logistic", "hist"))
    temperature = _fit_temperature(hist, fit_y)
    blend = _fit_blend(logistic, hist, fit_y)
    return {
        "hist_temperature": dict(kind="probability_temperature",
                                 data=dict(predictor=candidates["hist"], temperature=temperature)),
        "logistic_hist_blend": dict(kind="ensemble", data=dict(
            models=[candidates["logistic"], candidates["hist"]], counts=[1 - blend, blend])),
    }


def _class_report(labels: np.ndarray, probability: np.ndarray) -> dict:
    rows = []
    for index, name in enumerate(EVENTS):
        selected = labels == index
        true_probability = probability[:, index]
        tail = selected & (true_probability <= 0.01)
        rows.append({
            "event": name,
            "count": int(selected.sum()),
            "frequency": float(selected.mean()),
            "predicted_mean": float(true_probability.mean()),
            "log_loss": float(-np.log(true_probability[selected].clip(1e-12)).mean())
            if selected.any() else None,
            "low_probability_true_count": int(tail.sum()),
            "low_probability_true_log_loss": float(-np.log(true_probability[tail].clip(1e-12)).mean())
            if tail.any() else None,
        })
    return {"classes": rows}


def _calibration_report(labels: np.ndarray, probability: np.ndarray) -> list[dict]:
    edges = np.asarray((0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0))
    rows = []
    for event in range(len(EVENTS)):
        target = labels == event
        values = probability[:, event]
        for low, high in zip(edges[:-1], edges[1:], strict=True):
            selected = (values >= low) & ((values < high) if high < 1 else (values <= high))
            if selected.any():
                rows.append({
                    "event": EVENTS[event], "low": float(low), "high": float(high),
                    "count": int(selected.sum()),
                    "predicted": float(values[selected].mean()),
                    "observed": float(target[selected].mean()),
                })
    return rows


def _measure(labels: np.ndarray, probability: np.ndarray) -> dict:
    return {
        **scores(labels, probability),
        **_class_report(labels, probability),
        "calibration": _calibration_report(labels, probability),
    }


def main() -> None:
    from .fit import save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="已有训练特征分片目录")
    parser.add_argument("--checkpoint", type=Path, required=True, help="当前 ECHO 规划权重")
    parser.add_argument("--output", type=Path, required=True, help="诊断报告目录")
    parser.add_argument("--refit-event", action="store_true",
                        help="只重训事件 Logistic 和提升树候选")
    parser.add_argument("--checkpoint-output", type=Path,
                        help="按验证集选中的事件模型写出新 checkpoint")
    parser.add_argument("--rounds", type=int, default=36)
    parser.add_argument("--block-size", type=int, default=4_000_000)
    args = parser.parse_args()
    if min(args.rounds, args.block_size) < 1:
        parser.error("训练轮数和批大小必须为正")
    if args.checkpoint_output and not args.refit_event:
        parser.error("--checkpoint-output 需要同时启用 --refit-event")
    with (args.input / "manifest.json").open() as stream:
        manifest = json.load(stream)
    partitions = {
        name: sorted(args.input / path for path in manifest if path.startswith(name + "-"))
        for name in ("train", "val", "holdout")
    }
    if any(not paths for paths in partitions.values()):
        parser.error("需要 train、val 和 holdout 三个分区")

    with open_model(args.checkpoint, "rt") as stream:
        checkpoint = json.load(stream)
    event_payload = checkpoint["models"]["event"]
    width = len(read(partitions["val"][0], "event")[0][0])
    candidates = {}
    metadata = {"checkpoint_event_kind": event_payload["kind"], "refit_event": args.refit_event}
    if args.refit_event:
        fitted = train(partitions["train"], "event", len(EVENTS),
                       rounds=args.rounds, block_size=args.block_size)
        candidates.update(fitted)
        metadata["refit_candidates"] = sorted(fitted)
    else:
        candidates["checkpoint"] = event_payload

    fit_paths = partitions["val"][::2]
    select_paths = partitions["val"][1::2]
    fit_x, fit_y = _rows(fit_paths)
    select_x, select_y = _rows(select_paths)
    hold_x, hold_y = _rows(partitions["holdout"])

    probabilities = {}
    reports = {}
    for name, payload in candidates.items():
        predictor = load_predictor(payload, width, len(EVENTS))
        fit_probability = predictor.predict(fit_x)
        select_probability = predictor.predict(select_x)
        hold_probability = predictor.predict(hold_x)
        probabilities[name] = (fit_probability, select_probability, hold_probability)
        reports[name] = {
            "fit": _measure(fit_y, fit_probability),
            "validation": _measure(select_y, select_probability),
            "holdout": _measure(hold_y, hold_probability),
        }

    if "logistic" in probabilities and "hist" in probabilities:
        logistic = probabilities["logistic"]
        hist = probabilities["hist"]
        temperature = _fit_temperature(hist[0], fit_y)
        blend = _fit_blend(logistic[0], hist[0], fit_y)
        calibrated = tuple(_probability_temperature(row, temperature)
                           for row in hist)
        mixed = tuple((1.0 - blend) * left + blend * right
                      for left, right in zip(logistic, hist, strict=True))
        reports["hist_temperature"] = {
            "parameters": {"temperature": temperature},
            "fit": _measure(fit_y, calibrated[0]),
            "validation": _measure(select_y, calibrated[1]),
            "holdout": _measure(hold_y, calibrated[2]),
        }
        reports["logistic_hist_blend"] = {
            "parameters": {"hist_weight": blend},
            "fit": _measure(fit_y, mixed[0]),
            "validation": _measure(select_y, mixed[1]),
            "holdout": _measure(hold_y, mixed[2]),
        }

    selected = min(
        reports,
        key=lambda name: reports[name]["validation"]["log_loss"],
    )
    report = {
        "events": list(EVENTS),
        "metadata": metadata,
        "samples": {"fit": len(fit_y), "validation": len(select_y), "holdout": len(hold_y)},
        "selected_by_validation_log_loss": selected,
        "reports": reports,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "metrics.json", report)
    if args.checkpoint_output:
        if selected in candidates:
            selected_payload = candidates[selected]
        elif selected == "logistic_hist_blend":
            weight = reports[selected]["parameters"]["hist_weight"]
            selected_payload = {
                "kind": "ensemble",
                "data": {
                    "models": [candidates["logistic"], candidates["hist"]],
                    "counts": [1.0 - weight, weight],
                },
            }
        elif selected == "hist_temperature":
            selected_payload = dict(kind="probability_temperature", data=dict(
                predictor=candidates["hist"], temperature=reports[selected]["parameters"]["temperature"]))
        else:
            parser.error(f"当前不能写出选中的事件模型 {selected}")
        checkpoint["models"]["event"] = selected_payload
        save(args.checkpoint_output, checkpoint)
    print(json.dumps({
        "selected": selected,
        "validation": {name: row["validation"]["log_loss"] for name, row in reports.items()},
        "holdout": {name: row["holdout"]["log_loss"] for name, row in reports.items()},
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
