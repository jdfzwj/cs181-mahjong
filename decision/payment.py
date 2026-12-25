"""由可见场况预测荣和支付点数的离散概率分布。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .predictors import Predictor, load_predictor
from simulator import Position


# 天凤规则下牌谱中会出现的常见荣和支付，固定类别让训练和在线枚举一致。
PAYMENT_VALUES = (1000, 1300, 1500, 1600, 2000, 2300, 2400, 2600, 2900,
                  3200, 3900, 4300, 4800, 5200, 5800, 6400, 7700, 8000, 9600,
                  11600, 12000, 16000, 17400, 18000, 24000, 32000, 36000,
                  48000, 64000)
PAYMENT_COLUMNS = (
    "winner_dealer", "winner_riichi", "indicators", "hero_dealer", "live",
    "kyoku", "relative_seat", "winner_melds", "hero_score", "winner_score",
)


@dataclass(frozen=True)
class PaymentModel:
    predictor: Predictor
    values: tuple[int, ...] = PAYMENT_VALUES

    @classmethod
    def load(cls, payload: dict, columns: int | None = None) -> "PaymentModel":
        values = tuple(payload.get("values", PAYMENT_VALUES))
        width = payload.get("columns", columns or 3)
        return cls(load_predictor(payload["model"], width, len(values)), values)

    def distribution(self, position: Position, seat: int) -> tuple[tuple[float, int], ...]:
        x = np.asarray([payment_features(position, seat)], dtype=np.float32)
        probabilities = self.predictor.predict(x)[0]
        pairs = [(float(probability), value)
                 for probability, value in zip(probabilities, self.values, strict=True)
                 if probability > 1e-6]
        if not pairs:
            index = int(np.argmax(probabilities))
            return ((1.0, self.values[index]),)
        total = sum(probability for probability, _ in pairs)
        return tuple((probability / total, value) for probability, value in pairs)


def payment_features(position: Position, seat: int) -> tuple[float, ...]:
    """与训练标签一致的公开支付上下文。"""
    hero = position.player
    return (
        float(seat == position.dealer),
        float(position.players[seat].riichi),
        min(3, len(position.indicators)),
        float(position.dealer == hero),
        position.live_count / 70,
        position.kyoku / 8,
        (seat - hero) % 4 / 3,
        len(position.players[seat].melds) / 4,
        position.scores[hero] / 25000,
        position.scores[seat] / 25000,
    )
