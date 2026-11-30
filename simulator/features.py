"""一次出牌的线性特征。

同一巡里不变的部分只填一次。手里、副露、河牌各有四层，表示至少有几张。
随弃牌变的是牌种、弃牌后的手、每家对这张牌的放铳概率，以及向听、立直和这些量的乘积。
权重仍然从 0 开始，一维一个数。
"""

from __future__ import annotations

START: dict[str, int] = {}


def _put(name: str, values, out: list[float]) -> None:
    if name not in START:
        START[name] = len(out)
    out.extend(values)


def _planes(counts) -> list[float]:
    out = []
    for threshold in (1, 2, 3, 4):
        out.extend(1.0 if copies >= threshold else 0.0 for copies in counts)
    return out


def _one_hot(index: int, size: int) -> list[float]:
    values = [0.0] * size
    if 0 <= index < size:
        values[index] = 1.0
    return values


def _shape(counts: list[int], kind: int, aka: bool, dora: list[float], aka_left: int) -> list[float]:
    pairs = trips = isolated = ryanmen = kanchan = penchan = 0
    for suit in range(3):
        column = counts[suit * 9 : suit * 9 + 9]
        for rank, copies in enumerate(column):
            if copies == 2:
                pairs += 1
            elif copies >= 3:
                trips += 1
            linked = (
                (rank > 0 and column[rank - 1] > 0)
                or (rank < 8 and column[rank + 1] > 0)
                or (rank > 1 and column[rank - 2] > 0)
                or (rank < 7 and column[rank + 2] > 0)
            )
            if copies == 1 and not linked:
                isolated += 1
        for rank in range(8):
            if column[rank] and column[rank + 1]:
                if rank == 0 or rank == 7:
                    penchan += 1
                else:
                    ryanmen += 1
        for rank in range(7):
            if column[rank] and column[rank + 2] and column[rank + 1] == 0:
                kanchan += 1
    for copies in counts[27:]:
        if copies == 2:
            pairs += 1
        elif copies >= 3:
            trips += 1
        elif copies == 1:
            isolated += 1
    honors = sum(counts[27:])
    terminals = sum(counts[base] + counts[base + 8] for base in (0, 9, 18))
    simples = sum(counts[kind_index] for kind_index in range(27) if kind_index % 9 not in (0, 8))
    before = counts[kind] + 1
    linked = False
    if kind < 27:
        rank = kind % 9
        base = kind - rank
        linked = any(
            counts[base + other] > 0
            for other in (rank - 2, rank - 1, rank + 1, rank + 2)
            if 0 <= other <= 8
        )
    dora_in_hand = sum(counts[index] for index in range(34) if dora[index]) + aka_left
    return [
        pairs / 6,
        trips / 4,
        isolated / 13,
        ryanmen / 6,
        kanchan / 6,
        penchan / 4,
        honors / 13,
        terminals / 13,
        simples / 13,
        aka_left / 3,
        dora_in_hand / 8,
        1.0 if before == 2 else 0.0,
        1.0 if before >= 3 else 0.0,
        1.0 if before == 1 and not linked else 0.0,
        1.0 if dora[kind] else 0.0,
        1.0 if aka else 0.0,
    ]


def vector(
    kind: int,
    aka: bool,
    riichi: bool,
    already_riichi: bool,
    counts: list[int],
    ukeire: int,
    accept: list[int],
    distance: int,
    has_yaku: bool,
    probability: float,
    loss: float,
    chances: list[float],
    genbutsu: list[bool],
    meld: list[int],
    own_river: list[int],
    opp_rivers: list[list[int]],
    dora: list[float],
    indicators: list[float],
    aka_left: int,
    beliefs: list[tuple[float, float, float]],
    dealer: float,
    honba: float,
    turn: float,
    south: float,
    score_gap: float,
    sticks: float,
    score: float,
    leader: float,
    wall: float,
    n_melds: float,
    menzen: float,
    seat_wind: int,
    round_wind: int,
    mode: int = 1,
) -> list[float]:
    bucket = 0 if distance <= 0 else min(distance, 4)
    tenpai = 1.0 if distance <= 0 else 0.0
    yaku = 1.0 if has_yaku else 0.0
    declare = 1.0 if riichi else 0.0
    damaten = 1.0 if tenpai and yaku and not riichi and not already_riichi else 0.0
    danger = min(loss, 8000) / 8000
    useful = min(ukeire, 16) / 16
    shape = _shape(counts, kind, aka, dora, aka_left)
    dora_hand = shape[10]
    out: list[float] = []
    _put("bias", [1.0], out)
    _put("discard", _one_hot(kind, 34), out)
    _put("hand", _planes(counts), out)
    _put("meld", _planes(meld), out)
    _put("own_river", _planes(own_river), out)
    _put("opp_river", [bit for river in opp_rivers for bit in _planes(river)], out)
    _put("dora", dora, out)
    _put("indicator", indicators, out)
    _put("accept", _planes(accept), out)
    _put("deal_in", [probability if index == kind else 0.0 for index in range(34)], out)
    dealt = []
    for chance in chances:
        dealt.extend(chance if index == kind else 0.0 for index in range(34))
    _put("opp_deal", dealt, out)
    _put("loss_at", [danger if index == kind else 0.0 for index in range(34)], out)
    crossed = [0.0] * (5 * 34)
    crossed[bucket * 34 + kind] = 1.0
    _put("shanten_discard", crossed, out)
    _put("riichi_discard", [declare if index == kind else 0.0 for index in range(34)], out)
    _put("shape", shape, out)
    _put(
        "progress",
        [
            max(distance, 0) / 8,
            useful,
            tenpai,
            yaku,
            declare,
            damaten,
            1.0 if already_riichi else 0.0,
            wall,
            n_melds,
            menzen,
        ],
        out,
    )
    _put("threat", [min(probability, 1.0), danger, *chances, *[1.0 if safe else 0.0 for safe in genbutsu]], out)
    _put("context", [dealer, honba, turn, south, score_gap, sticks, score, leader], out)
    one_away = 1.0 if distance == 1 else 0.0
    farther = 1.0 if distance >= 2 else 0.0
    _put(
        "interact",
        [
            declare * useful,
            declare * danger,
            declare * yaku,
            declare * dora_hand,
            declare * wall,
            damaten * useful,
            damaten * danger,
            tenpai * danger,
            tenpai * useful,
            tenpai * dora_hand,
            one_away * danger,
            farther * danger,
        ],
        out,
    )
    _put("belief", [item for triple in beliefs for item in triple], out)
    rank = [0.0] * 9
    suit = [0.0] * 4
    if kind < 27:
        rank[kind % 9] = 1.0
        suit[kind // 9] = 1.0
    else:
        suit[3] = 1.0
    _put(
        "tile",
        rank
        + suit
        + [
            1.0 if kind == seat_wind else 0.0,
            1.0 if kind == round_wind else 0.0,
            1.0 if kind >= 31 else 0.0,
            1.0 if kind < 27 and kind % 9 in (0, 8) else 0.0,
            1.0 if kind >= 27 else 0.0,
            1.0 if kind < 27 and kind % 9 not in (0, 8) else 0.0,
            1.0 if aka else 0.0,
        ],
        out,
    )
    slots = [0.0] * (3 * 34)
    if 0 <= mode <= 2:
        slots[mode * 34 + kind] = 1.0
    _put("mode_discard", slots, out)
    _put("mode_danger", [danger if index == mode else 0.0 for index in range(3)], out)
    return out


def _probe() -> int:
    zeros = [0] * 34
    blank = [0.0] * 34
    return len(
        vector(
            0,
            False,
            False,
            False,
            zeros,
            0,
            zeros,
            1,
            False,
            0.0,
            0.0,
            [0.0, 0.0, 0.0],
            [False, False, False],
            zeros,
            zeros,
            [zeros, zeros, zeros],
            blank,
            blank,
            0,
            [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            27,
            27,
        )
    )


DIM = _probe()
