"""用于在线的轻量回归和梯度提升树。权重是数值数组，推理无需 sklearn。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
import ctypes
import os

import numpy as np

class Predictor(Protocol):
    def predict(self, features) -> np.ndarray: ...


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
        self.cut = np.asarray(payload["cut"], dtype=np.float64)
        self.left = np.asarray(payload["left"], dtype=np.int32)
        self.right = np.asarray(payload["right"], dtype=np.int32)
        self.value = np.asarray(payload["value"], dtype=np.float32)
        self.roots = np.asarray(payload["roots"], dtype=np.int32)
        self.depth = payload["depth"]
        self.classifier = payload["classifier"]
        self.temperature = payload.get("temperature", 1.0)

    def predict(self, features) -> np.ndarray:
        data = np.asarray(features, dtype=np.float32)
        if len(data) > 4096:
            return np.concatenate([self.predict(data[i:i+4096]) for i in range(0, len(data), 4096)])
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
    if kind == "ensemble":
        ensemble = Ensemble([load_predictor(m, columns, classes) for m in data["models"]],
                            np.asarray(data["counts"], float))
        library = os.environ.get("CS181_FOREST")
        return _native_ensemble(ensemble, columns, classes, library) if library else ensemble
    if kind == "logistic" and classes:
        return Logistic.load(data, columns, classes)
    if kind == "linear" and classes is None:
        return LinearScore.load(data)
    if kind == "trees":
        return BoostedTrees(data)
    if kind == "projected" and classes:
        return ProjectedClasses(load_predictor(data["predictor"], columns, len(data["labels"])),
                                data["labels"], classes)
    if kind == "binary_calibration" and classes == 2:
        return BinaryCalibration(load_predictor(data["predictor"], columns, classes),
                                 data["group_column"], data["curves"], columns)
    if kind == "probability_temperature" and classes:
        return ProbabilityTemperature(load_predictor(data["predictor"], columns, classes),
                                      data["temperature"])
    raise ValueError(f"未知预测器 {kind}")


class Ensemble:
    def __init__(self, models, weights):
        self.models = models
        self.weights = weights / weights.sum()

    def predict(self, x):
        return sum(w * m.predict(x) for w, m in zip(self.weights, self.models, strict=True))


@dataclass(frozen=True)
class ProbabilityTemperature:
    model: Predictor
    temperature: float

    def predict(self, features):
        return softmax(np.log(self.model.predict(features).clip(1e-12)) / self.temperature)


class ProjectedClasses:
    def __init__(self, model, labels: list[int], classes: int):
        self.model, self.labels, self.classes = model, labels, classes

    def predict(self, x) -> np.ndarray:
        probabilities = self.model.predict(x)
        if len(self.labels) == 1:
            shape = probabilities.shape[:-1]
            output = np.zeros((*shape, self.classes), dtype=np.float64)
            output[..., self.labels[0]] = 1.0
            return output
        output = np.zeros((*probabilities.shape[:-1], self.classes), dtype=np.float64)
        output[..., self.labels] = probabilities
        return output


class BinaryCalibration:
    """按可见的二元特征选择校准曲线，输出校准后的伯努利分布。"""

    def __init__(self, model: Predictor, group_column: int, curves: list, columns: int):
        if not 0 <= group_column < columns or len(curves) != 2:
            raise ValueError("校准分组与预测器特征不匹配")
        self.model, self.group_column = model, group_column
        self.curves = []
        for curve in curves:
            if curve is None:
                self.curves.append(None)
                continue
            knots, values = (np.asarray(curve[key], dtype=float) for key in ("knots", "values"))
            if (knots.ndim != 1 or len(knots) == 0 or values.shape != knots.shape
                    or not np.isfinite(knots).all() or not np.isfinite(values).all()
                    or knots[0] < 0 or knots[-1] > 1 or np.any(np.diff(knots) <= 0)
                    or values[0] < 0 or values[-1] > 1 or np.any(np.diff(values) < 0)):
                raise ValueError("二元校准曲线无效")
            self.curves.append((knots, values))

    def probabilities(self, p: np.ndarray, groups: np.ndarray) -> np.ndarray:
        adjusted = p.copy()
        for group, curve in enumerate(self.curves):
            if curve is not None:
                selected = groups == group
                adjusted[selected] = np.interp(p[selected], *curve)
        return adjusted

    def predict(self, features) -> np.ndarray:
        rows = np.asarray(features)
        probabilities = np.atleast_2d(self.model.predict(rows))[:, 1]
        adjusted = self.probabilities(probabilities, np.atleast_2d(rows)[:, self.group_column])
        result = np.column_stack((1 - adjusted, adjusted))
        return result[0] if rows.ndim == 1 else result


def _native_ensemble(ensemble, columns, classes, library):
    models = ensemble.models
    first = models[0]
    if isinstance(first, ProjectedClasses) and 1 < len(first.labels) <= 32 and all(
        isinstance(model, ProjectedClasses) and model.labels == first.labels for model in models
    ):
        # 支付和赢家模型的分片往往只拟合训练集中出现过的同一组类别。
        inner = Ensemble([model.model for model in models], ensemble.weights)
        predictor = _native_ensemble(inner, columns, len(first.labels), library)
        if isinstance(predictor, NativeForest):
            return ProjectedClasses(predictor, first.labels, classes)
    if isinstance(first, BoostedTrees) and (classes is None or classes <= 32) and all(
        isinstance(model, BoostedTrees) and model.temperature == 1 and model.roots.shape == first.roots.shape
        for model in models
    ):
        return NativeForest(ensemble, columns, classes, library)
    return ensemble


class NativeForest:
    """可选的小批次推理后端。部署时校验节点索引，并与 NumPy 路径比较。"""

    def __init__(self, ensemble, columns, classes, library):
        self.columns, self.classes = columns, classes
        self.run = ctypes.CDLL(library).forest
        ptr, num = ctypes.c_void_p, ctypes.c_int
        self.run.argtypes = [ptr, ptr, ptr, num, num, num, ptr, num, num, num, ptr]
        self.run.restype = None
        nodes, roots, biases = [], [], []
        self.shape = ensemble.models[0].roots.shape
        if self.shape[1] != (classes if classes and classes > 2 else 1) or self.shape[1] > 32:
            raise ValueError("提升树输出列数有误")
        offset = 0
        for tree in ensemble.models:
            n = len(tree.feature)
            if (np.any(tree.feature < 0) or np.any(tree.feature >= columns)
                    or tree.roots.shape != self.shape or tree.origin.size != self.shape[1]
                    or np.any(tree.roots < 0) or np.any(tree.roots >= n)
                    or np.any(tree.left < np.arange(n)) or np.any(tree.left >= n)
                    or np.any(tree.right < np.arange(n)) or np.any(tree.right >= n)
                    or np.any((tree.left == np.arange(n)) != (tree.right == np.arange(n)))):
                raise ValueError("提升树索引有误")
            nodes.append(np.column_stack([tree.feature, tree.cut, tree.left + offset,
                                          tree.right + offset, tree.value]))
            roots.append(tree.roots + offset)
            biases.append(tree.origin.ravel())
            offset += n
        self.nodes = np.ascontiguousarray(np.concatenate(nodes), dtype="f8")
        self.roots = np.ascontiguousarray(roots, dtype="i4")
        self.bias = np.concatenate([*biases, ensemble.weights])
        self.checked = False
        self.reference = ensemble

    def predict(self, x):
        data = np.ascontiguousarray(x, dtype="f4")
        single = data.ndim == 1
        data = np.atleast_2d(data)
        if data.ndim != 2 or data.shape[1] != self.columns:
            raise ValueError("推理特征列数有误")
        out = np.zeros((len(data), self.classes) if self.classes else len(data))
        self.run(self.nodes.ctypes.data, self.roots.ctypes.data, self.bias.ctypes.data, len(self.roots),
                 *self.shape, data.ctypes.data, len(data), self.columns, int(bool(self.classes)), out.ctypes.data)
        if not self.checked:
            if not np.allclose(self.reference.predict(data[:128]), out[:128], atol=1e-9, rtol=1e-9):
                raise RuntimeError("原生推理与导出模型不一致")
            self.checked = True
        return out[0] if single else out
