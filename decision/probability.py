"""用标准化的可见特征计算分类概率。参数以 JSON 保存，可在 CPU 上批量推理。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    exps = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class Logistic:
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    def predict(self, features) -> np.ndarray:
        values = (np.asarray(features) - self.center) / self.scale
        return softmax(values @ self.coef[:-1] + self.coef[-1])

    def dump(self) -> dict:
        return {"center": self.center.tolist(), "scale": self.scale.tolist(), "coef": self.coef.tolist()}

    @classmethod
    def load(cls, data: dict, columns: int, classes: int) -> Logistic:
        model = cls(*(np.asarray(data[key], dtype=float) for key in ("center", "scale", "coef")))
        if (
            model.center.shape != (columns,) or model.scale.shape != (columns,)
            or model.coef.shape != (columns + 1, classes) or not np.all(model.scale > 0)
            or not all(np.isfinite(values).all() for values in (model.center, model.scale, model.coef))
        ):
            raise ValueError("预测器参数与当前特征不匹配")
        return model
