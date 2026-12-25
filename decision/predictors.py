"""用于在线的轻量回归和梯度提升树。权重是数值数组，推理无需 sklearn。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .probability import Logistic, softmax


@dataclass(frozen=True)
class LinearScore:
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    bias: float

    def predict(self, features) -> np.ndarray:
        return (np.asarray(features) - self.center) / self.scale @ self.coef + self.bias

    @classmethod
    def load(cls, payload: dict) -> LinearScore:
        return cls(*(np.asarray(payload[key], dtype=np.float64) for key in ("center", "scale", "coef")),
                   float(payload["bias"]))


class BoostedTrees:
    """按行批量遍历 sklearn HistGradientBoosting 导出的普通阈值树。"""

    def __init__(self, payload: dict):
        self.origin = np.asarray(payload["offset"], dtype=np.float64)
        self.feature = np.asarray(payload["feature"], dtype=np.int16)
        self.cut = np.asarray(payload["cut"], dtype=np.float32)
        self.left = np.asarray(payload["left"], dtype=np.int32)
        self.right = np.asarray(payload["right"], dtype=np.int32)
        self.value = np.asarray(payload["value"], dtype=np.float32)
        self.roots = np.asarray(payload["roots"], dtype=np.int32)
        self.depth = payload["depth"]
        self.classifier = payload["classifier"]
        self.temperature = payload.get("temperature", 1.0)

    def predict(self, features) -> np.ndarray:
        data = np.asarray(features, dtype=np.float32)
        single = data.ndim == 1
        data = np.atleast_2d(data)
        node = np.broadcast_to(self.roots.ravel(), (len(data), self.roots.size))
        indices = np.arange(len(data))[:, None]
        # 叶子左右都指向自身，故只需固定次数迭代。
        for _ in range(self.depth):
            node = np.where(data[indices, self.feature[node]] <= self.cut[node], self.left[node], self.right[node])
        logits = self.value[node].reshape(len(data), *self.roots.shape).sum(axis=1, dtype=np.float64) + self.origin
        if self.classifier:
            if logits.shape[1] == 1:
                logits = np.column_stack((np.zeros(len(logits)), logits[:, 0]))
            output = softmax(logits / self.temperature)
        else:
            output = logits[:, 0]
        return output[0] if single else output


def load_predictor(payload: dict, columns: int, classes: int | None = None):
    kind = payload["kind"]
    data = payload["data"]
    if kind == "logistic" and classes:
        return Logistic.load(data, columns, classes)
    if kind == "linear" and classes is None:
        return LinearScore.load(data)
    if kind == "trees":
        return BoostedTrees(data)
    if kind == "projected" and classes:
        return ProjectedClasses(load_predictor(data["predictor"], columns, len(data["labels"])),
                                data["labels"], classes)
    raise ValueError(f"未知预测器 {kind}")


class ProjectedClasses:
    def __init__(self, model, labels: list[int], classes: int):
        self.model, self.labels, self.classes = model, labels, classes

    def predict(self, x) -> np.ndarray:
        probabilities = self.model.predict(x)
        output = np.zeros((*probabilities.shape[:-1], self.classes), dtype=np.float64)
        output[..., self.labels] = probabilities
        return output
