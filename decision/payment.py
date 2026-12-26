"""预测隐藏和牌的基本点，并按规则转换为四家联合支付。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .predictors import Predictor, load_predictor
from simulator import Position
from simulator.rules.tiles import Tile, counts_of, is_terminal_or_honor, next_dora
from simulator.settlement import Payment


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
BASE_PAYMENT_COLUMNS = (
    *PAYMENT_COLUMNS, "tile_known", "tile_terminal_or_honor", "tile_aka",
    "tile_dora", "live", "winner_discards", "payer_known", "known_base",
)
BASE_POINTS = tuple(sorted({min(2000, fu * 2 ** (han + 2))
                            for fu in (20, 25, *range(30, 121, 10)) for han in range(1, 5)}
                           | {2000, 3000, 4000, 6000, *(8000 * n for n in range(1, 7))}))
PAYMENT_CONTEXTS = tuple((event, dealer) for event in ("ron", "tsumo") for dealer in (False, True))


def base_points(han: int, fu: int) -> int:
    for threshold, points in ((13, 8000), (11, 6000), (8, 4000), (6, 3000), (5, 2000)):
        if han >= threshold:
            return points
    return min(2000, fu * 2 ** (han + 2))


def rounded(base: int, multiple: int) -> int:
    return (base * multiple + 99) // 100 * 100


def base_from_result(result, *, tsumo: bool, dealer: bool) -> int:
    if result.yakuman:
        return (result.tsumo_agari_ko // (2 if dealer else 1) if tsumo
                else result.ron_agari // (6 if dealer else 4))
    return base_points(result.han, result.fu)


def ura_base_points(position: Position, tile: Tile, result, *, tsumo: bool) -> tuple[int, ...]:
    hero = position.players[position.player]
    tiles = [*hero.hand, *(item for meld in hero.melds for item in meld.tiles)]
    if not tsumo:
        tiles.append(tile)
    hand = counts_of(tiles)
    bonuses = Counter()
    for kind, visible in enumerate(position.visible_counts()):
        bonuses[hand[next_dora(kind)]] += max(0, 4 - visible)
    slots = len(position.indicators)
    reachable = [{0}, *(set() for _ in range(slots))]
    for bonus, copies in bonuses.items():
        after = [set() for _ in reachable]
        for used, totals in enumerate(reachable):
            for count in range(min(copies, slots - used) + 1):
                after[used + count].update(total + bonus * count for total in totals)
        reachable = after
    return tuple(sorted({base_points(result.han + bonus, result.fu) for bonus in reachable[slots]}))


def win_payment(position: Position, winner: int, payer: int | None, base: int) -> Payment:
    seat = position.player
    return relative_win_payment((position.dealer - seat) % 4, (winner - seat) % 4,
                                None if payer is None else (payer - seat) % 4, base)


def relative_win_payment(dealer: int, winner: int, payer: int | None, base: int) -> Payment:
    """用本家相对座次构造支付模板，可跨局面复用。"""
    scores, bonus = [0] * 4, [0] * 4
    payers = [other for other in range(4) if other != winner] if payer is None else [payer]
    for other in payers:
        multiple = (2 if dealer in (winner, other) else 1) if payer is None else (
            6 if winner == dealer else 4
        )
        points = rounded(base, multiple)
        scores[winner] += points
        scores[other] -= points
        honba = 100 if payer is None else 300
        bonus[winner] += honba
        bonus[other] -= honba
    return Payment("win", winner, winner == dealer, tuple(scores), tuple(bonus),
                   winners=1 << winner, payer=-1 if payer is None else payer)


def merge_ron(payments: tuple[Payment, ...]) -> Payment:
    """同时荣和时由放铳者按顺时针顺序的首位赢家领取本场和供托。"""
    payer = payments[0].payer
    ordered = sorted(payments, key=lambda payment: (payment.receiver - payer) % 4)
    return Payment("win", ordered[0].receiver, any(payment.repeats for payment in ordered),
                   tuple(map(sum, zip(*(p.base for p in ordered)))),
                   ordered[0].honba,
                   winners=sum(p.winners for p in ordered), payer=payer)


def base_payment_features(position: Position, winner: int, payer: int | None,
                          tile: Tile | None, known: int = 0) -> tuple[float, ...]:
    substituted_payer = payer if payer is not None else (winner + 1) % 4
    row = list(payment_features(position, winner, substituted_payer, "ron" if payer is not None else "tsumo"))
    if payer is None:
        for i in (4, 5, 9, 12):
            row[i] = 0.
    return (*row, float(tile is not None),
            float(tile is not None and is_terminal_or_honor(tile.kind)),
            float(tile is not None and tile.aka),
            sum(tile is not None and tile.kind == next_dora(marker.kind) for marker in position.indicators),
            position.live_count / 70, len(position.players[winner].river) / 18,
            float(payer is not None), known / 2000)


@dataclass(frozen=True)
class BasePaymentModel:
    predictor: Predictor
    supported: tuple[tuple[int, ...], ...]

    @classmethod
    def load(cls, payload: dict) -> "BasePaymentModel":
        masks = tuple(tuple(row) for row in payload["supported"])
        if tuple(payload["values"]) != BASE_POINTS or len(masks) != len(PAYMENT_CONTEXTS) or any(
            not row or not set(row).issubset(BASE_POINTS) for row in masks
        ):
            raise ValueError("支付模型的训练类别表无效")
        return cls(load_predictor(payload["model"], len(BASE_PAYMENT_COLUMNS), len(BASE_POINTS)), masks)

    def support(self, position: Position, winner: int, payer: int | None) -> tuple[int, ...]:
        context = PAYMENT_CONTEXTS.index(("tsumo" if payer is None else "ron", winner == position.dealer))
        return self.supported[context]

    def distribution(self, position: Position, winner: int, payer: int | None,
                     tile: Tile | None = None, allowed: tuple[int, ...] = (),
                     known: int = 0) -> tuple[tuple[float, int], ...]:
        return self.distributions(position, [(winner, payer, tile, allowed, known)])[0]

    def distributions(self, position: Position,
                      queries: list[tuple[int, int | None, Tile | None, tuple[int, ...], int]]
                      ) -> list[tuple[tuple[float, int], ...]]:
        """一次预测所有不同的可见支付特征，并逐行约束合法档位。"""
        rows = [base_payment_features(position, winner, payer, tile, known)
                for winner, payer, tile, _, known in queries]
        unique = dict.fromkeys(rows)
        predictions = dict(zip(unique, self.predictor.predict(list(unique)), strict=True)) if unique else {}
        return [
            self._supported_distribution(predictions[row], self.support(position, winner, payer), allowed, known)
            for row, (winner, payer, _, allowed, known) in zip(rows, queries, strict=True)
        ]

    @staticmethod
    def _supported_distribution(probabilities, support, allowed, known):
        legal = set(support)
        if allowed:
            legal.intersection_update(allowed)
        if not legal:
            if known:
                return ((1.0, known),)
            raise ValueError("和牌支付没有可用的训练类别")
        pairs = [(float(p), points) for p, points in zip(probabilities, BASE_POINTS, strict=True)
                 if points in legal and p > 0]
        total = sum(p for p, _ in pairs)
        if total == 0:
            return tuple((1 / len(legal), points) for points in sorted(legal))
        return tuple((p / total, points) for p, points in pairs)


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
