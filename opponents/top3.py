"""用 RiichiEnv 的可见局面复现 master 的 Top3 弃牌排序输入。"""

from pathlib import Path
import gzip
import json

import numpy as np

from decision.policy import DiscardPolicy
from decision.actions import TOP3_ACTION_COLUMNS, native_action_score, top3_action_features
from decision.predictors import load_predictor
from decision.state import TurnView
from simulator.rules.tiles import Tile, counts_of, is_terminal_or_honor, next_dora
from simulator import Discard

FEATURE_COUNT = 448
PRIOR_COLUMNS = (437, 438, 439, 440)
LAYER_WIDTH = 768


class ReLUActionModel:
    """两层 ReLU 全动作候选评分器，推理只依赖 NumPy。"""

    def __init__(self, layers, center, scale):
        self.layers = layers
        self.center = np.asarray(center, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)

    @classmethod
    def load(cls, record: dict) -> "ReLUActionModel":
        if record.get("version") != 2 or record.get("objective") != "grouped-choice-softmax":
            raise ValueError("Top3 全动作权重版本或目标函数不匹配")
        layers = tuple((np.asarray(layer["weight"], dtype=np.float32),
                        np.asarray(layer["bias"], dtype=np.float32))
                       for layer in record["layers"])
        width = int(record.get("width", 768))
        if len(layers) != 3 or layers[0][0].shape[1] != len(TOP3_ACTION_COLUMNS):
            raise ValueError("Top3 全动作 ReLU 权重结构不符")
        shapes = ((width, len(TOP3_ACTION_COLUMNS)), (width, width), (1, width))
        for (weights, bias), shape in zip(layers, shapes, strict=True):
            if weights.shape != shape or bias.shape != (shape[0],):
                raise ValueError("Top3 全动作网络层尺寸不符")
            if not np.isfinite(weights).all() or not np.isfinite(bias).all():
                raise ValueError("Top3 全动作权重含非有限值")
        center, scale = np.asarray(record["center"], dtype=np.float32), np.asarray(record["scale"], dtype=np.float32)
        if center.shape != (len(TOP3_ACTION_COLUMNS),) or scale.shape != center.shape or np.any(scale <= 0):
            raise ValueError("Top3 全动作标准化参数不符")
        return cls(layers, center, scale)

    def scores(self, rows: np.ndarray) -> np.ndarray:
        hidden = (np.asarray(rows, dtype=np.float32) - self.center) / self.scale
        for weights, bias in self.layers[:-1]:
            hidden = np.maximum(hidden @ weights.T + bias, 0.)
        logits = hidden @ self.layers[-1][0].T + self.layers[-1][1]
        return logits[:, 0].astype(np.float64)

    def predict(self, rows: np.ndarray) -> np.ndarray:
        scores = self.scores(rows)
        scores -= scores.max()
        probability = np.exp(np.clip(scores, -60, 0))
        probability /= probability.sum()
        return np.column_stack((1 - probability, probability))


def _one_hot(index: int, size: int) -> list[int]:
    row = [0] * size
    row[index] = 1
    return row


def _public_features(view: TurnView) -> tuple[list, list[int], list[int], list[set[int]]]:
    pos = view.game
    hero = pos.players[view.player]
    rivers = [counts_of([item.tile for item in who.river]) for who in pos.players]
    melds = [counts_of([tile for group in who.melds for tile in group.tiles]) for who in pos.players]
    opponents = [(view.player + offset) % 4 for offset in (1, 2, 3)]
    features = []
    riichi_rivers = []
    for seat in opponents:
        who = pos.players[seat]
        features.extend((*rivers[seat], *melds[seat], who.riichi, len(who.melds), len(who.river)))
        if who.riichi:
            riichi_rivers.append({kind for kind, seen in enumerate(rivers[seat]) if seen})

    markers = counts_of(pos.indicators)
    dora = [0] * 34
    for marker in pos.indicators:
        dora[next_dora(marker.kind)] += 1
    # 原训练解析器只在通常摸牌时扣减 live，岭上摸牌不扣减。
    kans = sum(len(group.tiles) == 4 for who in pos.players for group in who.melds)
    features.extend((
        *markers, *dora,
        *(pos.scores[(view.player + i) % 4] / 25000 for i in range(4)),
        pos.kyoku, pos.honba, pos.sticks, pos.live_count + kans,
        view.player == pos.dealer, *_one_hot((view.player - pos.dealer) % 4, 4),
        *_one_hot(min(pos.kyoku // 4, 3), 4), *rivers[view.player], *melds[view.player], hero.riichi,
    ))
    return features, dora, pos.visible_counts(), riichi_rivers


def features(view: TurnView) -> np.ndarray:
    """顺序沿用 master 的 top3_data._rows，向听与进张用当前 RiichiEnv 实现。"""
    public, dora, seen, riichi_rivers = _public_features(view)
    drawn = Tile(view.game.draw) if view.game.draw is not None else None
    rows = []
    for action in view.actions:
        candidate = view.describe(action)
        tile = candidate.tile
        kind = tile.kind
        counts = counts_of(candidate.hand)
        suji = kind < 27 and any(
            kind + off in river for river in riichi_rivers
            for off in (-3, 3) if 0 <= kind % 9 + off < 9
        )
        rows.append((
            *public, *counts, *_one_hot(kind, 34), tile.aka, action.riichi,
            candidate.distance, candidate.ukeire / 10,
            any(kind in river for river in riichi_rivers),
            drawn is not None and (kind, tile.aka) == (drawn.kind, drawn.aka),
            suji, sum(n * d for n, d in zip(counts, dora, strict=True)) / 3,
            dora[kind], seen[kind] / 4, is_terminal_or_honor(kind), kind >= 27, len(riichi_rivers) / 3,
        ))
    return np.asarray(rows, dtype=np.float32)


class Top3(DiscardPolicy):
    """沿用 master 的两层 ReLU、限幅残差和四项先验，取合法动作最高分。"""

    def __init__(self, layers: tuple, prior: np.ndarray, action_model=None):
        self.layers = layers
        self.prior = prior
        self.action_model = action_model

    @classmethod
    def load(cls, checkpoint: Path, action_checkpoint: Path | None = None) -> "Top3":
        # 父进程读取一次。对局子进程只需 NumPy 即可推理。
        import torch

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        widths = (FEATURE_COUNT, LAYER_WIDTH, LAYER_WIDTH, 1)
        shapes = {"prior.weight": (1, len(PRIOR_COLUMNS))}
        for i, (d_in, d_out) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
            shapes[f"net.{2 * i}.weight"] = (d_out, d_in)
            shapes[f"net.{2 * i}.bias"] = (d_out,)
        if set(state) != set(shapes) or any(tuple(state[k].shape) != shape for k, shape in shapes.items()):
            raise ValueError("权重与 master 的 Top3 网络结构不符")
        arrays = {k: v.detach().float().contiguous().numpy().copy() for k, v in state.items()}
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Top3 权重含非有限值")
        layers = tuple((arrays[f"net.{i}.weight"].T.copy(), arrays[f"net.{i}.bias"]) for i in (0, 2, 4))
        action_model = None
        if action_checkpoint is not None:
            opener = gzip.open if action_checkpoint.suffix == ".gz" else open
            with opener(action_checkpoint, "rt", encoding="utf8") as stream:
                record = json.load(stream)
            if tuple(record.get("features", ())) != TOP3_ACTION_COLUMNS:
                raise ValueError("Top3 全动作权重的特征版本不匹配")
            action_model = (ReLUActionModel.load(record)
                            if record.get("kind") == "relu"
                            else load_predictor(record["model"], record["columns"], 2))
        return cls(layers, arrays["prior.weight"][0], action_model)

    def scores(self, rows: np.ndarray) -> np.ndarray:
        hidden = rows
        for weights, bias in self.layers[:-1]:
            hidden = np.maximum(hidden @ weights + bias, 0.)
        weights, bias = self.layers[-1]
        residual = np.tanh((hidden @ weights + bias)[:, 0]) * 6
        return residual + rows[:, PRIOR_COLUMNS] @ self.prior

    def choose(self, view: TurnView) -> Discard:
        if len(view.actions) == 1:
            return view.actions[0]
        return view.actions[int(self.scores(features(view)).argmax())]

    def choose_all(self, game, native, discards):
        if self.action_model is not None and (native or discards):
            choices = [*native, *discards]
            rows = top3_action_features(game, choices)
            scores = np.log(np.clip(self.action_model.predict(rows)[:, 1], 1e-5, 1.0))
            old = {}
            if discards:
                view = TurnView.from_position(game)
                old = {(Tile(action.uid).kind, Tile(action.uid).aka, action.riichi): score
                       for action, score in zip(view.actions, self.scores(features(view)), strict=True)}
            combined = []
            for score, choice in zip(scores, choices, strict=True):
                prior = old.get((Tile(choice.uid).kind, Tile(choice.uid).aka, choice.riichi), 0.) \
                    if isinstance(choice, Discard) else 0.
                combined.append((float(score) + 0.05 * float(prior), choice))
            return max(combined, key=lambda item: (item[0], repr(item[1])))[1]
        candidates = []
        if discards:
            view = TurnView.from_position(game)
            scores = self.scores(features(view))
            candidates.extend((float(score), 1, action) for score, action in zip(scores, view.actions, strict=True))
        if native:
            candidates.extend((100. if str(action.action_type).split(".")[-1] in ("RON", "TSUMO")
                               else native_action_score(game, action), 0, action) for action in native)
        return max(candidates, key=lambda item: (item[0], item[1], repr(item[2])))[2] if candidates else None
