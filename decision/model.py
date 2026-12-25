"""读取搜索所需的风险、结算事件和半庄顺位预测器。"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from .events import EventModel
from .actions import ACTION_COLUMNS
from .leaf import LeafModel, FEATURES, EVENTS
from .payment import PAYMENT_COLUMNS, PaymentModel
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
    events: EventModel
    leaf: LeafModel | None = None
    action: Predictor | None = None
    payment: PaymentModel | None = None

    @classmethod
    def load(cls, path: str | Path) -> PlanningModel:
        with open_model(Path(path), "rt") as stream:
            data = json.load(stream)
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
                load_predictor(models["action"], len(ACTION_COLUMNS), 2)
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


def schema_v2():
    return {**feature_schema(), "leaf": list(FEATURES), "outcomes": list(EVENTS)}


def schema_v3():
    return {**schema_v2(), "action": list(ACTION_COLUMNS), "payment": list(PAYMENT_COLUMNS)}
