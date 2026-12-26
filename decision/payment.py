"""由可见场况预测荣和支付点数的离散概率分布。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .predictors import Predictor, load_predictor
from simulator import Position


# 规则结算可产生的单家荣和总支付或自摸分摊支付，覆盖 1–4 番符数表、满贯以上及复合役满。
PAYMENT_VALUES = (300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1300, 1500,
                  1600, 1800, 2000, 2300, 2400, 2600, 2900, 3000, 3200, 3400,
                  3600, 3900, 4000, 4400, 4500, 4800, 5200, 5300, 5800, 6000,
                  6400, 6800, 7100, 7700, 8000, 8700, 9600, 10600, 11600, 12000,
                  16000, 18000, 24000, 32000, 36000, 48000, 64000, 96000, 144000)
PAYMENT_COLUMNS = (
    "event_ron", "event_tsumo", "winner_dealer", "winner_riichi", "payer_dealer",
    "payer_riichi", "indicators", "honba", "winner_dealer_relative_seat",
    "payer_dealer_relative_seat",
    "winner_melds", "winner_score", "payer_score",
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

    def distribution(self, position: Position, winner: int,
                     payer: int, event_type: str = "ron") -> tuple[tuple[float, int], ...]:
        x = np.asarray([payment_features(position, winner, payer, event_type)], dtype=np.float32)
        probabilities = self.predictor.predict(x)[0]
        pairs = [(float(probability), value)
                 for probability, value in zip(probabilities, self.values, strict=True)
                 if probability > 1e-6]
        if not pairs:
            index = int(np.argmax(probabilities))
            return ((1.0, self.values[index]),)
        pairs = sorted(pairs, reverse=True)[:8]
        total = sum(probability for probability, _ in pairs)
        return tuple((probability / total, value) for probability, value in pairs)


def payment_features(position: Position, winner: int, payer: int,
                     event_type: str) -> tuple[float, ...]:
    """以本家视角编码公开胜者、付款者、事件与结算场况。"""
    if event_type not in ("ron", "tsumo") or winner == payer:
        raise ValueError("支付样本必须是合法荣和或自摸付款关系")
    return (
        float(event_type == "ron"),
        float(event_type == "tsumo"),
        float(winner == position.dealer),
        float(position.players[winner].riichi),
        float(payer == position.dealer),
        float(position.players[payer].riichi),
        min(3, len(position.indicators)),
        min(10, position.honba) / 10,
        (winner - position.dealer) % 4 / 3,
        (payer - position.dealer) % 4 / 3,
        len(position.players[winner].melds) / 4,
        position.scores[winner] / 25000,
        position.scores[payer] / 25000,
    )
