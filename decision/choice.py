"""从同一隐藏局面反事实标签学习本家弃牌的最终价值。

ChoiceModel 只接收本家可见 Position。训练阶段的牌山和暗手用于产生标签，
不会保存进模型。它作为一个直接动作价值模型，可与有限搜索独立对照，也可
作为搜索的叶子排序和风险校正。
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from simulator import Discard

from .baseline import DiscardPolicy, Greedy
from .hand_features import FEATURES, MoveFeatures
from .model import PlanningModel
from .predictors import load_predictor
from .state import TurnView


class ChoiceModel:
    def __init__(self, planning: PlanningModel, predictor, target: str = "value", outcome=None, short=None):
        if target not in {"value", "net"}:
            raise ValueError("动作模型目标必须为 value 或 net")
        self.planning, self.predictor, self.target = planning, predictor, target
        self.outcome_predictor, self.short_predictor = outcome, short

    @classmethod
    def load(cls, path: str | Path, planning_path: str | Path, target: str = "value") -> ChoiceModel:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            artifact = json.load(stream)
        if tuple(artifact.get("features", ())) != FEATURES:
            raise ValueError("反事实动作模型的特征版本不匹配")
        if target not in artifact["models"]:
            raise ValueError(f"动作模型中没有 {target} 目标")
        classes = None
        outcome = load_predictor(artifact["models"]["outcome"], len(FEATURES), len(artifact["classes"]))
        short = load_predictor(artifact["models"]["short"], len(FEATURES), len(artifact["classes"]) + 1)
        return cls(
            PlanningModel.load(planning_path),
            load_predictor(artifact["models"][target], len(FEATURES), classes),
            target,
            outcome,
            short,
        )

    def values(self, view: TurnView) -> np.ndarray:
        features = MoveFeatures(view, self.planning.threat)
        return np.asarray(self.predictor.predict([features.row(action) for action in view.actions]), dtype=float)

    def rank(self, view: TurnView) -> list[Discard]:
        values = self.values(view)
        return [action for _, action in sorted(zip(values, view.actions, strict=True),
                                               key=lambda pair: (-pair[0], pair[1].riichi, pair[1].uid))]

    def event_probabilities(self, view: TurnView) -> np.ndarray:
        """返回各候选动作的局末事件概率，顺序为 artifact 中的 CLASSES。"""
        if self.outcome_predictor is None:
            raise RuntimeError("动作模型未包含 outcome 预测器")
        features = MoveFeatures(view, self.planning.threat)
        return np.asarray(self.outcome_predictor.predict([features.row(action) for action in view.actions]), dtype=float)

    def choose(self, view: TurnView) -> Discard:
        return self.rank(view)[0]


class ChoicePostRiichi(DiscardPolicy):
    def __init__(self, model: ChoiceModel):
        self.baseline = Greedy()
        self.model = model

    def choose(self, view: TurnView) -> Discard:
        if not view.post_riichi_choice:
            return self.baseline.choose(view)
        return self.model.choose(view)


def learned_choice_post_riichi(checkpoint, *, planning_checkpoint=None, target: str = "value") -> ChoicePostRiichi:
    """用于完整半庄和 Mortal 对战的策略工厂。"""
    planning_checkpoint = planning_checkpoint or checkpoint
    return ChoicePostRiichi(ChoiceModel.load(checkpoint, planning_checkpoint, target))


def _standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    scale = float(values.std())
    return (values - float(values.mean())) / (scale if scale > 1e-9 else 1.0)


class HybridPostRiichi(DiscardPolicy):
    """把离线动作价值作为搜索排序先验，而由有限深度搜索保留规则结算。

    直接模型容易受训练时的后续策略影响。混合策略只在同一局面的候选动作中
    标准化两个分数，再用 alpha 控制学习先验的强度，便于做消融和稳定性检查。
    """

    def __init__(self, planner, choice: ChoiceModel, alpha: float = 0.25, margin: float = 1e-4):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha 必须在 0 到 1 之间")
        if margin < 0:
            raise ValueError("margin 必须非负")
        self.planner, self.choice, self.alpha, self.margin = planner, choice, alpha, margin
        self.last_plan = None

    def choose(self, view: TurnView) -> Discard:
        if not view.post_riichi_choice:
            return self.planner.choose(view)
        self.last_plan = self.planner.plan(view)
        direct = self.choice.values(view)
        lookup = {(entry.action.uid, entry.action.riichi): (entry.value, entry.pruned)
                  for entry in self.last_plan.actions}
        plan_values = np.asarray([
            -1e9 if lookup.get((action.uid, action.riichi), (-1e9, True))[1]
            else lookup[(action.uid, action.riichi)][0]
            for action in view.actions
        ], dtype=float)
        # 训练标签来自固定后续策略，存在分布外误差。学习器只打破搜索认为
        # 几乎并列的候选，不能用一个异常预测把搜索动作替换掉。
        near = plan_values >= plan_values.max() - self.margin
        combined = np.full(len(view.actions), -np.inf)
        combined[near] = (1 - self.alpha) * _standardize(plan_values[near]) + self.alpha * _standardize(direct[near])
        return view.actions[int(np.argmax(combined))]
