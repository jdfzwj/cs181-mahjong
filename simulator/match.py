"""半庄和东风场。

起点 25000，返点也是 25000，没有奥卡。一位必要点数 30000，用来决定南入、西入和止局。
马点是 +15、+5、−5、−15。同点时座位号小的靠前，起家是 0。
"""

from __future__ import annotations

import random

from .game import (
    Discard,
    Game,
    Kyuushu,
    Pass,
    Ron,
    Tsumo,
)

UMA = (15, 5, -5, -15)


def rank_order(scores: list[int]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


class Match:
    def __init__(self, rng: random.Random | None = None, mode: str = "hanchan"):
        if mode not in ("hanchan", "tonpuu"):
            raise ValueError("mode 只能是 hanchan 或 tonpuu")
        self.rng = rng or random.Random()
        self.mode = mode
        self.scores = [25000, 25000, 25000, 25000]
        self.sticks = 0
        self.kyoku = 0
        self.honba = 0
        self.dealer = 0
        self.finished = False
        self.end_reason = ""
        self.hands = []

    def play_hand(self, policy) -> Game:
        if self.finished:
            raise RuntimeError("对局已经结束")
        game = Game(self.scores, self.sticks, self.kyoku, self.honba, self.dealer, self.rng)
        policy(game)
        if not game.finished or game.result is None:
            raise RuntimeError("这一局没有打完")
        self.sticks = game.sticks
        self.hands.append(game.result)
        self._advance(game)
        return game

    def play(self, policy, limit: int = 80) -> None:
        played = 0
        while not self.finished and played < limit:
            self.play_hand(policy)
            played += 1
        if not self.finished:
            self._finish("超过手数上限")

    def table_points(self) -> list[float]:
        order = rank_order(self.scores)
        points = [0.0] * len(self.scores)
        for place, player in enumerate(order):
            points[player] = (self.scores[player] - 25000) / 1000 + UMA[place]
        return points

    def _advance(self, game: Game) -> None:
        if any(score < 0 for score in self.scores):
            self._finish("击飞")
            return
        if self._overtime() and any(score >= 30000 for score in self.scores):
            self._finish("加时有人达到 30000")
            return
        renchan = self._is_renchan(game)
        if renchan and self._all_last() and self._dealer_is_top() and self.scores[self.dealer] >= 30000:
            self._finish("亲家止局")
            return
        if renchan:
            self.honba += 1
            return
        ending = self._ends_on_rotate()
        if game.result.kind == "win":
            self.honba = 0
        else:
            self.honba += 1
        if ending:
            self._finish(ending)
            return
        self.kyoku += 1
        self.dealer = (self.dealer + 1) % 4

    def _is_renchan(self, game: Game) -> bool:
        result = game.result
        if result.kind == "abort":
            return True
        if result.kind == "win":
            return any(win.winner == self.dealer for win in result.wins)
        return result.tenpai[self.dealer]

    def _overtime(self) -> bool:
        if self.mode == "tonpuu":
            return self.kyoku >= 4
        return self.kyoku >= 8

    def _all_last(self) -> bool:
        if self.mode == "tonpuu":
            return self.kyoku in (3, 7)
        return self.kyoku in (7, 11)

    def _dealer_is_top(self) -> bool:
        return rank_order(self.scores)[0] == self.dealer

    def _ends_on_rotate(self) -> str:
        top = max(self.scores)
        if self.mode == "hanchan":
            if self.kyoku == 11:
                return "西四局结束"
            if self.kyoku == 7 and top >= 30000:
                return "半庄结束"
            return ""
        if self.kyoku == 7:
            return "南四局结束"
        if self.kyoku == 3 and top >= 30000:
            return "东风战结束"
        return ""

    def _finish(self, reason: str) -> None:
        if self.sticks:
            self.scores[rank_order(self.scores)[0]] += 1000 * self.sticks
            self.sticks = 0
        self.finished = True
        self.end_reason = reason


def random_policy(rng: random.Random | None = None, aggression: float = 0.85):
    rng = rng or random.Random()

    def play(game: Game) -> None:
        steps = 0
        while not game.finished:
            steps += 1
            if steps > 500:
                raise RuntimeError("一局超过 500 步")
            actors = game.actors()
            if not actors:
                raise RuntimeError(f"没有行动者，阶段 {game.phase}")
            player = actors[0]
            actions = game.legal_actions(player)
            if not actions:
                raise RuntimeError(f"玩家 {player} 没有合法动作")
            game.act(player, _choose(actions, rng, aggression))

    return play


def _choose(actions, rng: random.Random, aggression: float):
    if any(isinstance(action, Tsumo) for action in actions) and rng.random() < aggression:
        return next(action for action in actions if isinstance(action, Tsumo))
    if any(isinstance(action, Ron) for action in actions) and rng.random() < aggression:
        return next(action for action in actions if isinstance(action, Ron))
    riichi = [action for action in actions if isinstance(action, Discard) and action.riichi]
    plain = [action for action in actions if isinstance(action, Discard) and not action.riichi]
    if riichi and rng.random() < 0.04:
        return rng.choice(riichi)
    if plain:
        return rng.choice(plain)
    calls = [action for action in actions if not isinstance(action, (Pass, Kyuushu, Ron, Tsumo))]
    if calls and rng.random() < 0.05:
        return rng.choice(calls)
    passes = [action for action in actions if isinstance(action, Pass)]
    if passes:
        return passes[0]
    return rng.choice(actions)
