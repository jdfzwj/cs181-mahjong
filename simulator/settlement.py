"""半庄场况和局末结算，供搜索分支与牌谱重建共用。"""

from __future__ import annotations

from dataclasses import dataclass

from .position import Position

Scores = tuple[int, int, int, int]


def seat_order(scores: Scores) -> list[int]:
    return sorted(range(4), key=lambda seat: (-scores[seat], seat))


def ranks(scores: Scores) -> Scores:
    order = seat_order(scores)
    return tuple(order.index(seat) + 1 for seat in range(4))


@dataclass(frozen=True, slots=True)
class Table:
    kyoku: int
    dealer: int
    honba: int
    sticks: int
    scores: Scores

    @classmethod
    def from_position(cls, pos: Position) -> Table:
        return cls(pos.kyoku, pos.dealer, pos.honba, pos.sticks, tuple(pos.scores))


@dataclass(frozen=True, slots=True)
class Settlement:
    """本局结算，kind 为 win、draw（荒牌流局）或 abort（途中流局）。"""

    scores: Scores
    sticks: int
    dealer_repeats: bool
    kind: str

    def advance(self, table: Table) -> tuple[Table | None, Scores]:
        """与当前引擎的四麻半庄终局条件对齐，返回下一局或最终四家点数。"""
        repeat = self.dealer_repeats
        order = seat_order(self.scores)
        wind, number = divmod(table.kyoku, 4)
        next_wind = wind + int(not repeat and table.dealer == 3)
        ended = min(self.scores) < 0
        if self.kind != "abort":
            if repeat:
                ended |= table.kyoku >= 7 and order[0] == table.dealer and self.scores[table.dealer] >= 30000
            else:
                ended |= next_wind >= 2 and (self.scores[order[0]] >= 30000 or next_wind > 2)
        if ended:
            final = tuple(score + (1000 * self.sticks if seat == order[0] else 0)
                          for seat, score in enumerate(self.scores))
            return None, final
        dealer = table.dealer if repeat else (table.dealer + 1) % 4
        kyoku = table.kyoku if repeat else (4 * next_wind + (number + 1) % 4)
        honba = table.honba + 1 if repeat or self.kind != "win" else 0
        return Table(kyoku, dealer, honba, self.sticks, self.scores), self.scores


@dataclass(frozen=True, order=True, slots=True)
class Payment:
    """以本家为相对座次 0 的结算模板。

    base 不含本场和供托。honba 是每一本场的四家支付，reaches 是弃牌后
    新支付立直棒的座位。receiver 为 -1 时供托留在桌上。
    """

    kind: str
    receiver: int
    repeats: bool
    base: Scores
    honba: Scores = (0, 0, 0, 0)
    reaches: int = 0
    winners: int = 0
    payer: int = -1

    def apply(self, table: Table, player: int, accepted: int, declare: bool) -> Settlement:
        reaches = (self.reaches | int(declare)) & ~accepted
        pot = table.sticks + reaches.bit_count()
        scores = tuple(
            table.scores[seat] + self.base[rel] + table.honba * self.honba[rel]
            - 1000 * bool(reaches & (1 << rel)) + (1000 * pot if rel == self.receiver else 0)
            for seat in range(4) for rel in [(seat - player) % 4]
        )
        return Settlement(scores, pot if self.receiver < 0 else 0, self.repeats, self.kind)

    @property
    def event(self) -> str:
        if self.kind != "win":
            return self.kind
        if self.winners & 1:
            return "hero_win"
        if self.payer == 0:
            return "hero_deal_in"
        if self.payer < 0:
            return "opponent_tsumo"
        return "opponent_ron"

    def dump(self) -> list:
        return [self.kind, self.receiver, self.repeats, self.base, self.honba,
                self.reaches, self.winners, self.payer]

    @classmethod
    def load(cls, row: list) -> Payment:
        kind, receiver, repeats, base, honba, reaches, winners, payer = row
        return cls(kind, receiver, repeats, tuple(base), tuple(honba), reaches, winners, payer)
