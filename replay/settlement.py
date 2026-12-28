"""从天凤 MJAI 提取实际的局末点数、供托、连庄和最终顺位标签。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from simulator import Position
from simulator.settlement import Payment, Settlement, Table

from .tenhou import ParseError

WINDS = {"E": 0, "S": 1, "W": 2, "N": 3}


def start_table(event: dict) -> Table:
    return Table(4 * WINDS[event["bakaze"]] + event["kyoku"] - 1,
                 event["oya"], event["honba"], event["kyotaku"], tuple(event["scores"]))


@dataclass(frozen=True)
class RecordedHand:
    start: Table
    result: Settlement
    deposits: tuple[tuple[int, int], ...]
    close_at: int
    closing_discard: int | None
    winners: tuple[tuple[int, int], ...]
    winner_amounts: tuple[tuple[int, int], ...]
    honba: tuple[int, int, int, int]

    def payment(self, game: Position, index: int) -> Payment:
        """将当前观测到局末的实际转移拆为牌款、本场和供托。"""
        player = game.player
        seats = [(player + rel) % 4 for rel in range(4)]
        deposits = Counter(seat for at, seat in self.deposits if at > index)
        base = [self.result.scores[seat] - game.scores[seat] + 1000 * deposits[seat]
                - self.honba[seat] * game.honba for seat in seats]
        receiver = -1
        if self.winners:
            receiver = (self.winners[0][0] - player) % 4
            base[receiver] -= 1000 * (game.sticks + deposits.total())
        if sum(base):
            raise ParseError("牌谱模板的牌款不守恒")
        winner_mask = sum(1 << ((seat - player) % 4) for seat, _ in self.winners)
        targets = {target for winner, target in self.winners if winner != target}
        payer = (next(iter(targets)) - player) % 4 if len(targets) == 1 else -1
        return Payment(
            self.result.kind, receiver, self.result.dealer_repeats, tuple(base),
            tuple(self.honba[seat] for seat in seats),
            sum(1 << rel for rel, seat in enumerate(seats) if deposits[seat]),
            winner_mask, payer,
        )


def settle_hand(events: list[dict], following: Table | None) -> RecordedHand:
    start = start_table(events[0])
    deposits = []
    wins = []
    amounts = []
    honba = [0] * 4
    scores = list(start.scores)
    sticks = start.sticks
    close_at, last_discard, closing_discard = -1, None, None
    draws = kans = 0
    kind = "draw"
    for index, event in enumerate(events[1:], 1):
        k = event["type"]
        if k == "reach_accepted":
            seat = event["actor"]
            deposits.append((index, seat))
            scores[seat] -= 1000
            sticks += 1
        elif k == "tsumo":
            draws += 1
            last_discard = None
        elif k == "dahai":
            last_discard = index
        elif k in ("kakan", "ankan", "daiminkan"):
            kans += 1
            last_discard = None
        elif k in ("hora", "ryukyoku"):
            if close_at < 0:
                close_at = index
                closing_discard = last_discard
            old = scores.copy()
            if "scores" in event and event["scores"] is not None:
                scores = list(event["scores"])
            elif "deltas" in event and event["deltas"] is not None:
                scores = [score + delta for score, delta in zip(scores, event["deltas"], strict=True)]
            if len(scores) != 4:
                raise ParseError("结算不是四人点数")
            if k == "hora":
                kind = "win"
                actor, target = event["actor"], event["target"]
                wins.append((actor, target))
                if actor == target:
                    for seat in range(4):
                        honba[seat] += 300 if seat == actor else -100
                else:
                    bonus = 300 if len(wins) == 1 else 0
                    honba[actor] += bonus
                    honba[target] -= bonus
                    amounts.append((actor, old[target] - scores[target] - bonus * start.honba))
                sticks = 0
            elif draws < 70 - kans:
                # 部分转换来源没有流局原因。用耗尽的摸牌数区分中途流局。
                kind = "abort"
    if close_at < 0 or sum(scores) + 1000 * sticks != sum(start.scores) + 1000 * start.sticks:
        raise ParseError("缺少结算或局末点数不守恒")
    if following is not None:
        if following.scores != tuple(scores) or following.sticks != sticks:
            raise ParseError("小局结算和下一局起始点数不一致")
        repeats = following.dealer == start.dealer
        if kind == "abort" and not repeats:
            kind = "draw"
    elif wins:
        repeats = any(winner == start.dealer for winner, _ in wins)
    else:
        changes = [0] * 4
        for _, seat in deposits:
            changes[seat] += 1000
        gains = [score - before + deposit for score, before, deposit in zip(scores, start.scores, changes)]
        repeats = kind == "abort" or gains[start.dealer] > 0 or not any(gains)
    return RecordedHand(start, Settlement(tuple(scores), sticks, repeats, kind), tuple(deposits),
                        close_at, closing_discard, tuple(wins), tuple(amounts), tuple(honba))


def final_scores(hand: RecordedHand) -> tuple[int, int, int, int]:
    scores = list(hand.result.scores)
    top = max(range(4), key=lambda seat: (scores[seat], -seat))
    scores[top] += 1000 * hand.result.sticks
    return tuple(scores)
