"""批量估计离散结算分支的效用。相同点数结果共享半庄价值预测。"""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np

from simulator import Position
from simulator.rules.tiles import Tile
from simulator.settlement import Payment, Settlement, Table

from .events import draw_payment
from .payment import BasePaymentModel, merge_ron, relative_win_payment
from .value import OutcomeValue


@dataclass(frozen=True, slots=True)
class Result:
    kind: str
    winners: int = 0
    payer: int = -1
    declare: bool = False
    reaches: int = 0


@lru_cache(maxsize=128)
def _win_templates(dealer: int, winners: tuple[int, ...], payer: int | None,
                   support: tuple[tuple[int, ...], ...]) -> tuple[Payment, ...]:
    payments = [tuple(relative_win_payment(dealer, winner, payer, base) for base in bases)
                for winner, bases in zip(winners, support, strict=True)]
    return payments[0] if len(payments) == 1 else tuple(map(merge_ron, product(*payments)))


class LearnedOutcomes:
    """固定一张公开桌况的结算效用表。每次决策重算各档位概率。"""

    def __init__(self, model: BasePaymentModel, evaluate: OutcomeValue):
        self.model, self.evaluate = model, evaluate
        self.grids: dict[tuple, np.ndarray] = {}
        self._grids: dict[str, dict[tuple, np.ndarray]] = {
            evaluate.objective: self.grids,
        }
        self._settlements: dict[tuple, tuple[Settlement, ...]] = {}

    def values(self, pos: Position, table: Table, accepted: int,
               requests: Iterable[tuple[Result, Tile | None]]) -> dict[tuple[Result, Tile | None], float]:
        return self.values_multi(pos, table, accepted, requests, (self.evaluate,))[0]

    def values_multi(self, pos: Position, table: Table, accepted: int,
                     requests: Iterable[tuple[Result, Tile | None]],
                     evaluators: Iterable[OutcomeValue], *, visible_ron=None) -> tuple[
                         dict[tuple[Result, Tile | None], float], ...]:
        """共享一次支付分布和结算枚举，计算多个效用目标。

        顺位和点数目标使用完全相同的隐藏支付分支。它们只在结算后的
        `Settlement -> utility` 映射上不同，因此不应重复调用支付预测器。
        """
        evaluators = tuple(evaluators)
        if not evaluators:
            return ()
        hero = pos.player
        dealer = (pos.dealer - hero) % 4
        requests = dict.fromkeys(requests)
        results, settlement_batches, queries = {}, {}, {}
        visible_support = tuple(base for _, base in visible_ron) if visible_ron is not None else None
        for result in dict.fromkeys(result for result, _ in requests):
            payer = (hero + result.payer) % 4 if result.payer >= 0 else None
            relative = tuple(seat for seat in range(4) if result.kind == "win" and result.winners & (1 << seat))
            winners = tuple((hero + seat) % 4 for seat in relative)
            support = tuple(visible_support if winner == hero and visible_support is not None
                            else self.model.support(pos, winner, payer) for winner in winners)
            key = table, accepted, result, support
            results[result] = key, winners, payer, support
            if key not in self._settlements:
                if result.kind == "draw":
                    payments = (draw_payment(result.winners, dealer),)
                elif result.kind == "abort":
                    payments = (Payment("abort", -1, True, (0, 0, 0, 0)),)
                else:
                    payments = _win_templates(dealer, relative, None if payer is None else result.payer, support)
                settlements = tuple(
                    replace(payment, reaches=result.reaches).apply(table, hero, accepted, result.declare)
                    if result.reaches else payment.apply(table, hero, accepted, result.declare)
                    for payment in payments
                )
                self._settlements[key] = settlements
            settlements = self._settlements[key]
            settlement_batches[key] = settlements

        for evaluator in evaluators:
            cache = self._grids.setdefault(evaluator.objective, {})
            missing = []
            missing_settlements = []
            for key, batch in settlement_batches.items():
                if key not in cache:
                    missing.append((key, batch))
                    missing_settlements.extend(batch)
            if missing:
                values = np.asarray(evaluator.many(table, missing_settlements))
                start = 0
                for key, batch in missing:
                    size = len(batch)
                    cache[key] = values[start:start + size]
                    start += size

        for result, tile in requests:
            _, winners, payer, support = results[result]
            queries.update({(winner, payer, tile): bases for winner, bases in zip(winners, support, strict=True)
                            if winner != hero or visible_ron is None})
        distributions = self.model.distributions(pos, [(w, p, t, (), 0) for w, p, t in queries])
        weights = {}
        for (query, bases), pairs in zip(queries.items(), distributions, strict=True):
            probability = {base: prob for prob, base in pairs}
            weights[query] = np.fromiter((probability.get(base, 0.) for base in bases), dtype=float)
        visible_weights = np.array([prob for prob, _ in visible_ron]) if visible_ron is not None else None
        outputs = []
        for evaluator in evaluators:
            cache = self._grids[evaluator.objective]
            out = {}
            for result, tile in requests:
                key, winners, payer, support = results[result]
                grid = cache[key].reshape(tuple(map(len, support)))
                vectors = [visible_weights if winner == hero and visible_ron is not None
                           else weights[winner, payer, tile] for winner in winners]
                if len(vectors) == 2:
                    out[result, tile] = float(vectors[0] @ grid @ vectors[1])
                elif vectors:
                    out[result, tile] = float(vectors[0] @ grid)
                else:
                    out[result, tile] = float(grid)
            outputs.append(out)
        return tuple(outputs)
