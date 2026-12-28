"""逐家估计听牌以及在听牌条件下可以荣和候选牌的概率。

训练和推理共用这里的可见特征。训练采样用对手暗手生成监督标签。
自己的弃牌形成的振听为确定约束，其他安全信息交给概率估计处理。
"""

from __future__ import annotations

from math import log1p

import numpy as np

from simulator.rules.tiles import Tile, is_terminal_or_honor, next_dora
from simulator import Position

from .predictors import BinaryCalibration, Predictor

SEAT_FEATURES = (
    "live", "late", "discards", "opened", "opened_late", "concealed_kan", "edge_early", "edge_recent",
    "tedashi_present", "tedashi_edge", "tedashi_age", "dealer", "relative_score", "flushing",
    "riichi_opponents", "opened_edge_recent", "closed_late",
)
DANGER_FEATURES = (
    *SEAT_FEATURES, "riichi", "terminal", "honor", "rank2_8", "rank3_7", "rank4_6", "akadora",
    "visible", "honor_visible", "side_suji_count", "one_wall", "wall_pairs", "no_suji_middle",
    "dora", "dora_neighbor", "same_rank_riichi", "near_riichi", "opponent_suit_fraction",
    "terminal_suji", "dealer_honor", "recent_other_discards", "opened_honor", "riichi_suji",
    "riichi_visible", "recent_tedashi_neighbor", "self_seat_wind", "round_wind_or_dragon",
)


class ThreatFeatures:
    def __init__(self, pos: Position):
        self.pos = pos
        self.visible = pos.visible_counts()
        self.rivers = [[item.tile.kind for item in who.river] for who in pos.players]
        self.discarded = [set(kinds) for kinds in self.rivers]
        self.doras = {next_dora(t.kind) for t in pos.indicators}
        self.riichis = sum(p.riichi for p in pos.players)
        self._seat = {}

    def seat(self, seat: int) -> tuple:
        if seat in self._seat:
            return self._seat[seat]
        pos = self.pos
        who = pos.players[seat]
        kinds = self.rivers[seat]
        num = len(kinds)
        early, recent = kinds[:5], kinds[-5:]
        opened = sum(meld.native.opened for meld in who.melds)
        progress = 1 - min(70, max(0, pos.live_count)) / 70
        last = who.last_tedashi
        tedashi_index = pos.history.last_tedashi_index[seat]
        if tedashi_index >= 0 and pos.history.river_lengths[seat] == num:
            last_index = num - tedashi_index - 1
        else:
            last_index = next((age for age, row in enumerate(reversed(who.river))
                               if last is not None and row.tile.uid == last.uid), None)
        suits = [sum(t // 9 == suit for t in kinds) for suit in range(3)]
        result = (
            1 - progress, max(progress - 0.6, 0), num / 18, opened, opened * progress,
            len(who.melds) - opened, sum(map(is_terminal_or_honor, early)) / max(1, len(early)),
            sum(map(is_terminal_or_honor, recent)) / max(1, len(recent)),
            last is not None, last is not None and is_terminal_or_honor(last.kind),
            log1p(last_index) if last_index is not None else 0.0,
            seat == pos.dealer, (pos.scores[seat] - sum(pos.scores) / 4) / 10000,
            max(suits) / max(1, num), self.riichis - who.riichi,
            opened * sum(map(is_terminal_or_honor, recent)) / max(1, len(recent)),
            progress if opened == 0 else 0.0,
        )
        self._seat[seat] = result
        return result

    def guaranteed_safe(self, seat: int, tile: Tile) -> bool:
        return (tile.kind in self.discarded[seat]
                or self.pos.history.safe_after_riichi(seat, tile.kind))

    def danger(self, seat: int, tile: Tile) -> tuple:
        pos = self.pos
        who = pos.players[seat]
        kind = tile.kind
        honor = kind >= 27
        rank = kind % 9
        terminal = not honor and rank in (0, 8)
        edge_rank = min(rank, 8 - rank)
        river = self.discarded[seat]
        suji = walls = pairs = suit_freq = 0
        if not honor:
            suit = kind - rank
            value = lambda k: self.visible[suit + k]
            suji = sum(suit + r in river for r in (rank - 3, rank + 3) if 0 <= r < 9)
            walls = sum(value(r) >= 4 for r in (rank - 1, rank + 1) if 0 <= r < 9)
            pairs = sum(
                any(value(r) >= 4 for r in range(left, left + 3) if r != rank)
                for left in range(max(0, rank - 2), min(rank, 6) + 1)
            )
            suit_freq = sum(t // 9 == kind // 9 for t in self.rivers[seat]) / max(1, len(who.river))
        declaration = next((row.tile.kind for row in who.river if row.riichi), None)
        last = who.last_tedashi
        recent = sum(kind in self.rivers[other][-3:] for other in range(4) if other != seat)
        shown = self.visible[kind] - 1
        return (
            *self.seat(seat), who.riichi, terminal, honor,
            not honor and edge_rank == 1, not honor and edge_rank == 2, not honor and edge_rank >= 3,
            tile.aka, shown, shown if honor else 0, suji, walls, pairs, not honor and not suji and not terminal,
            kind in self.doras, not honor and any(d // 9 == kind // 9 and abs(d - kind) == 1 for d in self.doras),
            not honor and declaration is not None and declaration < 27 and rank == declaration % 9,
            not honor and declaration is not None and kind // 9 == declaration // 9 and abs(kind - declaration) <= 2,
            suit_freq, terminal and suji > 0, seat == pos.dealer and honor, recent,
            sum(meld.native.opened for meld in who.melds) if honor else 0, who.riichi * suji,
            who.riichi * shown, not honor and last is not None and kind // 9 == last.kind // 9
            and abs(kind - last.kind) <= 2,
            kind == 27 + (seat - pos.dealer) % 4,
            kind == 27 + pos.kyoku // 4 or kind >= 31,
        )


class ThreatModel:
    def __init__(self, tenpai: Predictor, ron: Predictor):
        self.tenpai, self.ron = tenpai, ron

    def estimate(self, pos: Position, tiles: list[Tile], *,
                 use_calibration: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """返回绝对座次排列的听牌概率和候选牌 × 座次的可荣和概率。"""
        features = ThreatFeatures(pos)
        seats = [seat for seat in range(4) if seat != pos.player]
        ready = self.ready(pos, features)
        # 普通弃牌与追立共用即时荣和风险。同牌种、同赤牌属性的实体牌也只评估一次。
        keys = [(tile.kind, tile.aka) for tile in tiles]
        distinct = dict(zip(keys, tiles, strict=True))
        representatives = list(distinct.values())
        indices = [(i, seat) for i, tile in enumerate(representatives) for seat in seats
                   if not features.guaranteed_safe(seat, tile)]
        probabilities = np.zeros((len(representatives), 4))
        if indices:
            x = [features.danger(seat, representatives[i]) for i, seat in indices]
            predictor = self.ron
            if not use_calibration and isinstance(predictor, BinaryCalibration):
                predictor = predictor.model
            conditional = predictor.predict(x)[:, 1]
            i, seat = zip(*indices)
            probabilities[i, seat] = ready[list(seat)] * conditional
        lookup = {key: i for i, key in enumerate(distinct)}
        return ready, probabilities[[lookup[key] for key in keys]]

    def ready(self, pos: Position, features: ThreatFeatures | None = None) -> np.ndarray:
        features = features or ThreatFeatures(pos)
        seats = [seat for seat in range(4) if seat != pos.player]
        unknown = [seat for seat in seats if not pos.players[seat].riichi]
        ready = np.zeros(4)
        ready[[seat for seat in seats if pos.players[seat].riichi]] = 1
        if unknown:
            ready[unknown] = self.tenpai.predict([features.seat(seat) for seat in unknown])[:, 1]
        return ready
