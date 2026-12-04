"""两层出牌网络。

第一层只看牌桌，不读任何暗手。三家共用同一组权重，各自输出向听、五种听牌形、面数和点棒。
局势只读分数、局数、宝牌和自己已经亮出的牌。
第二层读这三家、局势和自己的手，给一张弃牌一个偏好。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .game import Discard, Game
from .tiles import next_dora

SHAPES = ("ryanmen", "kanchan", "penchan", "shanpon", "tanki")
WIDTH = 8
SEAT_IN = 34 + 34 + 3
CONTEXT_IN = 34 + 34 + 4 + 4 + 1 + 4 + 4 + 34 + 34 + 1
THREAT = 1 + len(SHAPES) + 1 + 1
DISCARD_IN = WIDTH + 3 * THREAT + 34 + 34 + 2


@dataclass(frozen=True)
class TableView:
    seats: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]
    context: tuple[float, ...]


@dataclass(frozen=True)
class DiscardView:
    table: TableView
    hand: tuple[float, ...]
    kind: int
    aka: float
    declare: float
    uid: int


class JudgmentNet(nn.Module):
    margin = 1.0

    def __init__(self, learning: bool = False, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.seat = nn.Linear(SEAT_IN, WIDTH)
        self.shanten_head = nn.Linear(WIDTH, 1)
        self.shape_head = nn.Linear(WIDTH, len(SHAPES))
        self.width_head = nn.Linear(WIDTH, 1)
        self.point_head = nn.Linear(WIDTH, 1)
        self.context = nn.Linear(CONTEXT_IN, WIDTH)
        self.discard = nn.Linear(DISCARD_IN, 1)
        self.learning = learning
        self._small()
        self.opt = torch.optim.SGD(self.parameters(), lr=0.01)

    def _small(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.constant_(module.bias, 0.01)

    def threats(self, table: TableView) -> torch.Tensor:
        rows = []
        for seat in table.seats:
            hidden = torch.relu(self.seat(torch.tensor(seat, dtype=torch.float32)))
            rows.append(
                torch.cat(
                    [
                        self.shanten_head(hidden),
                        self.shape_head(hidden),
                        self.width_head(hidden),
                        self.point_head(hidden),
                    ]
                )
            )
        return torch.stack(rows)

    def situation(self, table: TableView) -> torch.Tensor:
        return torch.relu(self.context(torch.tensor(table.context, dtype=torch.float32)))

    def forward(self, view: DiscardView) -> torch.Tensor:
        threat = self.threats(view.table).reshape(-1)
        kind = torch.zeros(34)
        kind[view.kind] = 1.0
        hand = torch.tensor(view.hand, dtype=torch.float32)
        extra = torch.tensor([view.aka, view.declare], dtype=torch.float32)
        return self.discard(torch.cat([self.situation(view.table), threat, hand, kind, extra])).squeeze(-1)

    def choose(self, view) -> Discard:
        actions = [action for action in view.actions if isinstance(action, Discard)]
        best = actions[0]
        best_key = None
        with torch.no_grad():
            for action in actions:
                value = float(self.forward(view.candidate(action)))
                key = (value, -view.kind(action), -action.uid)
                if best_key is None or key > best_key:
                    best_key = key
                    best = action
        return best

    def learn(self, view, shown: Discard) -> None:
        actions = [action for action in view.actions if isinstance(action, Discard)]
        if shown not in actions or len(actions) < 2:
            return
        self.opt.zero_grad()
        scores = torch.stack([self.forward(view.candidate(action)) for action in actions])
        index = actions.index(shown)
        loss = scores.new_zeros(())
        for other in range(len(actions)):
            if other == index:
                continue
            loss = loss + torch.relu(self.margin - (scores[index] - scores[other]))
        loss.backward()
        self.opt.step()

    def save(self, path: str | Path) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path) -> None:
        self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def learn_threat(self, table: TableView, target: torch.Tensor) -> None:
        self.opt.zero_grad()
        loss = torch.nn.functional.mse_loss(self.threats(table), target)
        loss.backward()
        self.opt.step()

    def pair_values(self, view, shown: Discard | None, table: TableView, target: torch.Tensor) -> tuple[float | None, float]:
        with torch.no_grad():
            threat = float(torch.nn.functional.mse_loss(self.threats(table), target))
            margin = self._margin(view, shown)
        if margin is None:
            return None, threat
        return float(margin), threat

    def learn_pair(self, view, shown: Discard | None, table: TableView, target: torch.Tensor, threat_scale: float) -> None:
        self.opt.zero_grad()
        loss = threat_scale * torch.nn.functional.mse_loss(self.threats(table), target)
        margin = self._margin(view, shown)
        if margin is not None:
            loss = loss + margin
        loss.backward()
        self.opt.step()

    def _margin(self, view, shown: Discard | None) -> torch.Tensor | None:
        actions = [action for action in view.actions if isinstance(action, Discard)]
        if shown not in actions or len(actions) < 2:
            return None
        scores = torch.stack([self.forward(view.candidate(action)) for action in actions])
        index = actions.index(shown)
        loss = scores.new_zeros(())
        for other in range(len(actions)):
            if other == index:
                continue
            loss = loss + torch.relu(self.margin - (scores[index] - scores[other]))
        return loss


def public_table(game: Game, player: int) -> TableView:
    seats = tuple(_seat_row(game, (player + offset) % 4) for offset in (1, 2, 3))
    return TableView(seats, tuple(_context_row(game, player)))


def _seat_row(game: Game, seat: int) -> tuple[float, ...]:
    who = game.players[seat]
    river = _count(item.tile.kind for item in who.river)
    melds = _count(tile.kind for meld in who.melds for tile in meld.tiles)
    flags = (1.0 if who.riichi else 0.0, float(len(who.melds)), float(len(who.river)))
    return tuple(river + melds + list(flags))


def _context_row(game: Game, player: int) -> list[float]:
    indicators = [0.0] * 34
    dora = [0.0] * 34
    for index in range(game.n_dora):
        marker = game.dead[5 + 2 * index]
        if marker is None:
            continue
        indicators[marker.kind] += 1.0
        dora[next_dora(marker.kind)] += 1.0
    who = game.players[player]
    scores = [game.scores[(player + offset) % 4] / 25000.0 for offset in range(4)]
    seat = [0.0] * 4
    seat[(player - game.dealer) % 4] = 1.0
    wind = [0.0] * 4
    wind[min(game.kyoku // 4, 3)] = 1.0
    own_river = _count(item.tile.kind for item in who.river)
    own_melds = _count(tile.kind for meld in who.melds for tile in meld.tiles)
    return (
        indicators
        + dora
        + scores
        + [float(game.kyoku), float(game.honba), float(game.sticks), float(len(game.live))]
        + [1.0 if player == game.dealer else 0.0]
        + seat
        + wind
        + own_river
        + own_melds
        + [1.0 if who.riichi else 0.0]
    )


def _count(kinds) -> list[float]:
    row = [0.0] * 34
    for kind in kinds:
        row[kind] += 1.0
    return row
