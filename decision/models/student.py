"""两层出牌网络。

第一层只看牌桌，不读任何暗手。三家共用同一组权重，各自输出向听、五种听牌形、面数和点棒。
局势只读分数、局数、宝牌和自己已经亮出的牌。
第二层读这三家、局势和自己的手，给一张弃牌一个偏好。
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from simulator import Discard

from ..agent import DiscardPolicy
from ..encoding import SHAPES, DiscardView, TableView

WIDTH = 8
SEAT_IN = 34 + 34 + 3
CONTEXT_IN = 34 + 34 + 4 + 4 + 1 + 4 + 4 + 34 + 34 + 1
THREAT = 1 + len(SHAPES) + 1 + 1
DISCARD_IN = WIDTH + 3 * THREAT + 34 + 34 + 2


class JudgmentNet(nn.Module, DiscardPolicy):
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
