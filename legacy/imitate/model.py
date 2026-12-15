"""用 438 维牌桌和候选牌特征直接预测弃牌偏好。"""

import torch
from torch import nn

from decision import DiscardPolicy, TurnView
from models.encoding import EncodedTurn
from riichi.shanten import shanten

FEAT = 3 * 71 + 154 + 34 + 34 + 3


class Imitate(nn.Module, DiscardPolicy):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEAT, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats).squeeze(-1)

    @torch.inference_mode()
    def choose(self, view: TurnView):
        scores = self(candidate_rows(EncodedTurn(view.game, view.actions)).to(self.net[0].weight.device))
        return view.actions[int(scores.argmax())]


def candidate_rows(view: EncodedTurn) -> torch.Tensor:
    table = view.table
    context = table.context
    seats = [value for seat in table.seats for value in seat]
    rows = []
    for action in view.actions:
        cand = view.candidate(action)
        kind = [0.0] * 34
        kind[cand.kind] = 1.0
        counts = [int(value) for value in cand.hand]
        distance = float(shanten(counts))
        rows.append(seats + list(context) + list(cand.hand) + kind + [cand.aka, cand.declare, distance])
    return torch.tensor(rows, dtype=torch.float32)
