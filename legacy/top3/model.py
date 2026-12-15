"""给每一张候选牌补上接受枚数、现物和摸切。

训练和对局推理共用 448 维候选特征。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from decision import DiscardPolicy, TurnView
from models.encoding import EncodedTurn
from riichi.shanten import shanten
from riichi.tiles import RED
from riichi.ukeire import improving_tiles

BASE = 3 * 71 + 154 + 34 + 34 + 3
EXTRA = 10
FEAT = BASE + EXTRA
SHANTEN = BASE - 1
UKEIRE = BASE
GENBUTSU = BASE + 1
TSUMO = BASE + 2


def _marks(table, kind: int) -> tuple[float, float, float]:
    genbutsu = 0.0
    suji = 0.0
    riichi = 0.0
    for seat in table.seats:
        if seat[68] <= 0:
            continue
        riichi += 1.0
        river = seat[:34]
        if river[kind] > 0:
            genbutsu = 1.0
        if kind >= 27:
            continue
        number = kind % 9
        suit = kind // 9
        for delta in (-3, 3):
            other = number + delta
            if 0 <= other <= 8 and river[suit * 9 + other] > 0:
                suji = 1.0
    return genbutsu, suji, riichi


def candidate_rows(view: EncodedTurn) -> np.ndarray:
    """训练牌谱和在线决策使用同一组候选特征。"""
    table = view.table
    context = table.context
    seen, drawn = view.visible, view.draw
    remaining = [4 - int(n) for n in seen]
    dora = context[34:68]
    seats = [value for seat in table.seats for value in seat]
    rows = []
    for action in view.actions:
        cand = view.candidate(action)
        counts = [int(value) for value in cand.hand]
        kind = cand.kind
        dist = float(shanten(counts))
        accept = sum(improving_tiles(counts, remaining)) / 10.0
        genbutsu, suji, riichi = _marks(table, kind)
        tsumo = 0.0
        if drawn is not None and kind == drawn // 4 and (cand.aka > 0) == (drawn in RED):
            tsumo = 1.0
        kept = sum(float(cand.hand[tile]) * dora[tile] for tile in range(34))
        honor = 1.0 if kind >= 27 else 0.0
        terminal = 1.0 if honor or kind % 9 in (0, 8) else 0.0
        one = [0.0] * 34
        one[kind] = 1.0
        rows.append(
            seats
            + list(context)
            + list(cand.hand)
            + one
            + [cand.aka, cand.declare, dist, accept, genbutsu, tsumo, suji, kept / 3.0, float(dora[kind]), seen[kind] / 4.0, terminal, honor, riichi / 3.0]
        )
    return np.asarray(rows, dtype=np.float32)


class Ranker(nn.Module, DiscardPolicy):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEAT, 768),
            nn.ReLU(),
            nn.Linear(768, 768),
            nn.ReLU(),
            nn.Linear(768, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.prior = nn.Linear(4, 1, bias=False)
        with torch.no_grad():
            self.prior.weight.copy_(torch.tensor([[-15.0, 0.15, 4.0, 2.0]]))
        for param in self.prior.parameters():
            param.requires_grad = False

    @torch.inference_mode()
    def choose(self, view: TurnView):
        rows = candidate_rows(EncodedTurn(view.game, view.actions))
        scores = self(torch.as_tensor(rows, device=self.prior.weight.device))
        return view.actions[int(scores.argmax())]

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        raw = torch.stack(
            (feats[..., SHANTEN], feats[..., UKEIRE], feats[..., GENBUTSU], feats[..., TSUMO]),
            dim=-1,
        )
        residual = torch.tanh(self.net(feats).squeeze(-1)) * 6.0
        return residual + self.prior(raw).squeeze(-1)
