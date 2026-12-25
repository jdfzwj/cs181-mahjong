"""读取搜索所需的风险、结算事件和半庄顺位预测器。"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from .events import EventModel
from .hanchan import RANK_FEATURES
from .probability import Logistic
from .leaf import LeafModel, FEATURES, EVENTS
from .predictors import load_predictor
from .threat import DANGER_FEATURES, SEAT_FEATURES, ThreatModel

VERSION = 1


def feature_schema() -> dict:
    return {"tenpai": list(SEAT_FEATURES), "ron": list(DANGER_FEATURES), "rank": list(RANK_FEATURES)}


def open_model(path: Path, mode: str):
    return gzip.open(path, mode, encoding="utf-8") if path.suffix == ".gz" else path.open(mode, encoding="utf-8")


@dataclass(frozen=True)
class PlanningModel:
    threat: ThreatModel
    rank: Logistic
    events: EventModel
    leaf: LeafModel | None = None

    @classmethod
    def load(cls, path: str | Path) -> PlanningModel:
        with open_model(Path(path), "rt") as stream:
            data = json.load(stream)
        if data["version"] == 2:
            if data["features"] != schema_v2():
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
