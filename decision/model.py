"""读取搜索所需的风险、结算事件和半庄顺位预测器。"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from .events import EventModel
from .actions import ACTION_COLUMNS, LEGACY_ACTION_COLUMNS
from .events import RESPONSE_FEATURES, RESPONSE_VALUE_FEATURES, ROLES
from .leaf import (LEGACY_FULL_FEATURES, LeafModel, RankResidual, FEATURES,
                   FULL_FEATURES, V5_FULL_FEATURES, EVENTS)
from .payment import BASE_PAYMENT_COLUMNS, BASE_POINTS, PAYMENT_COLUMNS, BasePaymentModel, PaymentModel
from .predictors import Logistic, Predictor, load_predictor
from .threat import DANGER_FEATURES, SEAT_FEATURES, ThreatModel
from .value import RANK_FEATURES

VERSION = 1


def feature_schema() -> dict:
    return {"tenpai": list(SEAT_FEATURES), "ron": list(DANGER_FEATURES), "rank": list(RANK_FEATURES)}


def open_model(path: Path, mode: str):
    return gzip.open(path, mode, encoding="utf-8") if path.suffix == ".gz" else path.open(mode, encoding="utf-8")


@dataclass(frozen=True)
class PlanningModel:
    threat: ThreatModel
    rank: Predictor
    events: EventModel | None
    leaf: LeafModel | None = None
    action: Predictor | None = None
    payment: PaymentModel | BasePaymentModel | None = None
    roles: Predictor | None = None
    response: Predictor | None = None
    reach: Predictor | None = None
    response_value: Predictor | None = None

    @classmethod
    def load(cls, path: str | Path) -> PlanningModel:
        with open_model(Path(path), "rt") as stream:
            data = json.load(stream)
        if data["version"] in (5, 6, 7):
            corrected = data["version"] in (6, 7)
            schema = {5: schema_v5, 6: schema_v6, 7: schema_v7}[data["version"]]()
            if data["features"] != schema:
                raise ValueError(f"ECHO v{data['version']} 特征定义不一致")
            models = data["models"]
            rank = load_predictor(models["rank"], len(RANK_FEATURES), 4)
            leaf_value = load_leaf_value(models["value"], rank, len(FULL_FEATURES))
            return cls(
                ThreatModel(load_predictor(models["tenpai"], len(SEAT_FEATURES), 2),
                            load_predictor(models["ron"], len(DANGER_FEATURES), 2)),
                rank,
                None,
                LeafModel(load_predictor(models["points"], len(FULL_FEATURES)),
                          leaf_value,
                          load_predictor(models["event"], len(FULL_FEATURES), len(EVENTS)),
                          extended=True, corrected=corrected),
                None,
                BasePaymentModel.load(models["payment"]),
                load_predictor(models["roles"], len(FULL_FEATURES) + len(EVENTS) - 1, len(ROLES)),
                load_predictor(models["response"], len(RESPONSE_FEATURES), 2) if corrected else None,
                load_predictor(models["reach"], len(FULL_FEATURES), 16) if corrected else None,
                load_predictor(models["response_value"], len(RESPONSE_VALUE_FEATURES))
                if data["version"] == 7 else None,
            )
        if data["version"] == 4:
            if data["features"] != schema_v4():
                raise ValueError("全动作 v4 模型特征定义不一致")
            models = data["models"]
            rank = load_predictor(models["rank"], len(RANK_FEATURES), 4)
            leaf_value = load_leaf_value(models["value"], rank, len(LEGACY_FULL_FEATURES))
            return cls(
                ThreatModel(load_predictor(models["tenpai"], len(SEAT_FEATURES), 2),
                            load_predictor(models["ron"], len(DANGER_FEATURES), 2)),
                rank,
                None,
                LeafModel(load_predictor(models["points"], len(LEGACY_FULL_FEATURES)),
                          leaf_value,
                          load_predictor(models["event"], len(LEGACY_FULL_FEATURES), len(EVENTS))),
                None,
                BasePaymentModel.load(models["payment"]),
                load_predictor(models["roles"], len(LEGACY_FULL_FEATURES) + len(EVENTS) - 1, len(ROLES)),
            )
        if data["version"] in (2, 3):
            expected = schema_v2() if data["version"] == 2 else schema_v3()
            if data["features"] != expected:
                raise ValueError("训练特征定义不一致")
            models = data["models"]
            return cls(
                ThreatModel(load_predictor(models["tenpai"], len(SEAT_FEATURES), 2),
                            load_predictor(models["ron"], len(DANGER_FEATURES), 2)),
                load_predictor(models["rank"], len(RANK_FEATURES), 4),
                EventModel(models["events"]),
                LeafModel(load_predictor(models["points"], len(FEATURES)),
                          load_predictor(models["value"], len(FEATURES)),
                          load_predictor(models["event"], len(FEATURES), len(EVENTS))),
                load_predictor(models["action"], len(LEGACY_ACTION_COLUMNS), 2)
                if "action" in models else None,
                PaymentModel.load(models["payment"], 3) if "payment" in models else None,
            )
        if data["version"] != VERSION or data["features"] != feature_schema():
            raise ValueError("模型文件版本或特征与本仓库不匹配")
        models = data["models"]
        return cls(
            ThreatModel(
                Logistic.load(models["tenpai"], len(SEAT_FEATURES), 2),
                Logistic.load(models["ron"], len(DANGER_FEATURES), 2),
            ),
            Logistic.load(models["rank"], len(RANK_FEATURES), 4),
            EventModel(models["events"]),
        )


def load_leaf_value(payload: dict, rank: Predictor, width: int | None = None) -> Predictor:
    width = len(FULL_FEATURES) if width is None else width
    if payload["kind"] == "rank_residual":
        correction = load_predictor(payload["data"]["correction"], width)
        return RankResidual(rank, correction)
    return load_predictor(payload, width)


def schema_v2():
    return {**feature_schema(), "leaf": list(FEATURES), "outcomes": list(EVENTS)}


def schema_v3():
    return {**schema_v2(), "action": list(LEGACY_ACTION_COLUMNS), "payment": list(PAYMENT_COLUMNS)}


def schema_v4():
    return {**schema_v2(), "leaf": list(LEGACY_FULL_FEATURES), "action": list(ACTION_COLUMNS),
            "payment": list(BASE_PAYMENT_COLUMNS),
            "base_points": list(BASE_POINTS), "roles": [list(role) for role in ROLES]}


def schema_v5():
    return {**schema_v2(), "leaf": list(V5_FULL_FEATURES), "action": list(ACTION_COLUMNS),
            "payment": list(BASE_PAYMENT_COLUMNS),
            "base_points": list(BASE_POINTS), "roles": [list(role) for role in ROLES]}


def schema_v6():
    return {**schema_v5(), "leaf": list(FULL_FEATURES), "response": list(RESPONSE_FEATURES)}


def schema_v7():
    return {**schema_v6(), "response_value": list(RESPONSE_VALUE_FEATURES)}
