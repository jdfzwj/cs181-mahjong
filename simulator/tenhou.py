"""天凤牌谱。

按 mjlog 的顺序读每一次弃牌，不回放进 Game，也不调用 Mortal。
第一层的排列和 public_table 相同。暗手只用来算向听、听牌形和点棒。
点棒是已翻开的指示牌下，听牌荣和里点数最高的一面，单位是千点。里宝不算。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from .game import Discard, _chi_forbid
from .hand import decompositions, is_chiitoitsu, is_kokushi
from .net import SHAPES, DiscardView, TableView
from .score import ron_points
from .shanten import shanten
from .tiles import EAST, next_dora
from .yaku import MeldView, ScoreContext, menzen, score_hand

RED = (16, 52, 88)
POINT_UNIT = 1000.0
DRAW = "TUVW"
DISCARD = "DEFG"


class ParseError(Exception):
    pass


@dataclass
class MeldRec:
    kind: str
    tiles: tuple[int, ...]


@dataclass
class Seat:
    hand: list[int] = field(default_factory=list)
    river: list[int] = field(default_factory=list)
    melds: list[MeldRec] = field(default_factory=list)
    riichi: bool = False
    double_riichi: bool = False
    forbid: set[int] = field(default_factory=set)


@dataclass
class Table:
    seats: list[Seat]
    dealer: int
    kyoku: int
    honba: int
    sticks: int
    scores: list[int]
    indicators: list[int]
    live: int = 70
    calls_happened: bool = False
    just_drew: list[bool] = field(default_factory=lambda: [False, False, False, False])
    last_draw: list[int | None] = field(default_factory=lambda: [None, None, None, None])
    last_discard: int | None = None
    last_discarder: int | None = None
    expect_rinshan: int | None = None


@dataclass
class Decision:
    table: TableView
    target: tuple[tuple[float, ...], ...]
    view: "LogView"
    shown: Discard | None


class LogView:
    def __init__(self, table: TableView, actions: list[Discard], hand: list[int]):
        self.actions = actions
        self._table = table
        self._hand = hand
        self.visible = None
        self._cache: dict[tuple, DiscardView] = {}

    def kind(self, action: Discard) -> int:
        return action.uid // 4

    def candidate(self, action: Discard) -> DiscardView:
        aka = action.uid in RED
        key = (self.kind(action), aka, action.riichi)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        counts = [0.0] * 34
        removed = False
        for tid in self._hand:
            if not removed and tid // 4 == key[0] and (tid in RED) == aka:
                removed = True
                continue
            counts[tid // 4] += 1.0
        cached = DiscardView(self._table, tuple(counts), key[0], 1.0 if aka else 0.0, 1.0 if action.riichi else 0.0, action.uid)
        self._cache[key] = cached
        return cached


def suitable(type_code: int) -> bool:
    return (type_code & 0x02) == 0 and (type_code & 0x04) == 0 and (type_code & 0x10) == 0


def decode_meld(m: int) -> tuple[str, tuple[int, ...], int, int | None]:
    source = m & 3
    if m & 0x4:
        packed = m >> 10
        called_at = packed % 3
        packed //= 3
        base = (packed // 7) * 9 + packed % 7
        offsets = ((m >> 3) & 3, (m >> 5) & 3, (m >> 7) & 3)
        tiles = tuple((base + i) * 4 + offsets[i] for i in range(3))
        return "chi", tiles, source, tiles[called_at]
    if m & 0x8:
        packed = m >> 9
        called_at = packed % 3
        kind = packed // 3
        unused = (m >> 5) & 3
        tiles = tuple(kind * 4 + i for i in range(4) if i != unused)
        return "pon", tiles, source, tiles[called_at]
    if m & 0x10:
        kind = (m >> 9) // 3
        added = kind * 4 + ((m >> 5) & 3)
        tiles = tuple(kind * 4 + i for i in range(4))
        return "kakan", tiles, source, added
    kind = (m >> 8) // 4
    tiles = tuple(kind * 4 + i for i in range(4))
    return ("ankan" if source == 0 else "daiminkan"), tiles, source, None


def read_match(text: str, labels: bool = True) -> tuple[list[Decision], int]:
    root = ET.fromstring(text)
    type_code = 0
    for elem in root:
        if elem.tag == "GO":
            type_code = int(elem.attrib.get("type", "0"))
            break
    if not suitable(type_code):
        return [], 0
    decisions: list[Decision] = []
    errors = 0
    hand: list[ET.Element] = []
    started = False
    for elem in root:
        if elem.tag == "INIT":
            if started:
                errors += _consume(hand, decisions, labels)
            hand = [elem]
            started = True
            continue
        if started:
            hand.append(elem)
    if started:
        errors += _consume(hand, decisions, labels)
    return decisions, errors


def _consume(hand: list[ET.Element], decisions: list[Decision], labels: bool) -> int:
    try:
        decisions.extend(_hand(hand, labels))
    except ParseError:
        return 1
    return 0


def _hand(elems: list[ET.Element], labels: bool) -> list[Decision]:
    init = elems[0]
    seed = [int(part) for part in init.attrib["seed"].split(",")]
    table = Table(
        seats=[Seat() for _ in range(4)],
        dealer=int(init.attrib["oya"]),
        kyoku=seed[0],
        honba=seed[1],
        sticks=seed[2],
        scores=[int(part) * 100 for part in init.attrib["ten"].split(",")],
        indicators=[seed[5]],
    )
    for seat in range(4):
        table.seats[seat].hand = [int(part) for part in init.attrib[f"hai{seat}"].split(",")]
    out: list[Decision] = []
    pending: int | None = None
    for elem in elems[1:]:
        tag = elem.tag
        if tag in ("AGARI", "RYUUKYOKU"):
            break
        if tag == "DORA":
            table.indicators.append(int(elem.attrib["hai"]))
            continue
        if tag == "REACH":
            who = int(elem.attrib["who"])
            if elem.attrib["step"] == "1":
                pending = who
            else:
                pending = None
                table.scores = [int(part) * 100 for part in elem.attrib["ten"].split(",")]
                table.sticks += 1
                seat = table.seats[who]
                seat.riichi = True
                if len(seat.river) == 1 and not table.calls_happened:
                    seat.double_riichi = True
            continue
        if tag == "N":
            _call(table, int(elem.attrib["who"]), int(elem.attrib["m"]))
            continue
        if tag in ("UN", "BYE"):
            continue
        if tag[:1] in DRAW and tag[1:].isdigit():
            _draw(table, DRAW.index(tag[:1]), int(tag[1:]))
            continue
        if tag[:1] in DISCARD and tag[1:].isdigit():
            seat = DISCARD.index(tag[:1])
            tid = int(tag[1:])
            out.append(_decision(table, seat, tid, pending == seat, labels))
            _drop(table, seat, tid)
            continue
        if tag[:1] in DRAW + DISCARD:
            raise ParseError(tag)
    return out


def _draw(table: Table, seat: int, tid: int) -> None:
    if table.expect_rinshan is not None and seat != table.expect_rinshan:
        raise ParseError("岭上摸牌对不上")
    if table.live == 70 and seat != table.dealer:
        raise ParseError("第一张摸牌不是庄家")
    if table.expect_rinshan == seat:
        table.expect_rinshan = None
    else:
        table.live -= 1
    table.seats[seat].hand.append(tid)
    table.last_draw[seat] = tid
    table.just_drew[seat] = True


def _drop(table: Table, seat: int, tid: int) -> None:
    hand = table.seats[seat].hand
    if tid not in hand:
        raise ParseError("打出的牌不在手里")
    hand.remove(tid)
    table.seats[seat].river.append(tid)
    table.seats[seat].forbid = set()
    table.just_drew[seat] = False
    table.last_discard = tid
    table.last_discarder = seat


def _call(table: Table, who: int, code: int) -> None:
    kind, tiles, source, called = decode_meld(code)
    seat = table.seats[who]
    if kind == "ankan":
        for tid in tiles:
            if tid not in seat.hand:
                raise ParseError("暗杠的牌不在手里")
            seat.hand.remove(tid)
        seat.melds.append(MeldRec("ankan", tiles))
    elif kind == "kakan":
        if called is None or called not in seat.hand:
            raise ParseError("加杠的牌不在手里")
        seat.hand.remove(called)
        placed = False
        for meld in seat.melds:
            if meld.kind == "pon" and meld.tiles[0] // 4 == called // 4:
                meld.kind = "kakan"
                meld.tiles = tiles
                placed = True
                break
        if not placed:
            raise ParseError("加杠没有对应的碰")
    else:
        if table.last_discard is None or table.last_discarder is None:
            raise ParseError("鸣牌没有上一张弃牌")
        if (who + source) % 4 != table.last_discarder:
            raise ParseError("鸣牌来源对不上")
        taken = table.last_discard if kind == "daiminkan" else called
        if taken != table.last_discard or taken not in tiles:
            raise ParseError("鸣的牌对不上")
        for tid in tiles:
            if tid == taken:
                continue
            if tid not in seat.hand:
                raise ParseError("鸣牌不在手里")
            seat.hand.remove(tid)
        seat.melds.append(MeldRec(kind, tiles))
        if kind == "pon":
            seat.forbid = {taken // 4}
        elif kind == "chi":
            others = [tid // 4 for tid in tiles if tid != taken]
            seat.forbid = set(_chi_forbid(taken // 4, others[0], others[1]))
    table.calls_happened = True
    table.just_drew[who] = False
    if kind in ("ankan", "daiminkan", "kakan"):
        table.expect_rinshan = who


def _decision(table: Table, seat: int, tid: int, declare: bool, labels: bool = True) -> Decision:
    actions = _actions(table, seat)
    view = LogView(public_from(table, seat), actions, list(table.seats[seat].hand))
    view.visible = _locked(table, seat)
    view.draw = table.last_draw[seat] if table.just_drew[seat] else None
    shown = None
    aka = tid in RED
    for action in actions:
        if view.kind(action) == tid // 4 and (action.uid in RED) == aka and action.riichi == declare:
            shown = action
            break
    target = threat_target(table, seat) if labels else ((0.0,) * 8,) * 3
    return Decision(view._table, target, view, shown)


def _actions(table: Table, seat: int) -> list[Discard]:
    who = table.seats[seat]
    if who.riichi:
        drawn = table.last_draw[seat]
        if drawn is None:
            return []
        return [Discard(drawn, False)]
    actions = []
    seen = set()
    closed = menzen(tuple(MeldView(meld.kind, tuple(tid // 4 for tid in meld.tiles)) for meld in who.melds))
    for tid in who.hand:
        kind = tid // 4
        if kind in who.forbid:
            continue
        aka = tid in RED
        if (kind, aka) in seen:
            continue
        seen.add((kind, aka))
        actions.append(Discard(tid, False))
        if closed and table.just_drew[seat] and table.scores[seat] >= 1000 and table.live >= 4 and _tenpai_after(who, tid):
            actions.append(Discard(tid, True))
    return actions


def _tenpai_after(who: Seat, tid: int) -> bool:
    counts = [0] * 34
    for item in who.hand:
        if item != tid:
            counts[item // 4] += 1
    return shanten(counts, 4 - len(who.melds)) == 0


def public_from(table: Table, player: int) -> TableView:
    seats = tuple(_seat_row(table.seats[(player + offset) % 4]) for offset in (1, 2, 3))
    return TableView(seats, tuple(_context_row(table, player)))


def threat_target(table: Table, player: int) -> tuple[tuple[float, ...], ...]:
    return tuple(_threat(table, (player + offset) % 4) for offset in (1, 2, 3))


def _seat_row(seat: Seat) -> tuple[float, ...]:
    river = _count(seat.river)
    melds = _count(tid for meld in seat.melds for tid in meld.tiles)
    flags = (1.0 if seat.riichi else 0.0, float(len(seat.melds)), float(len(seat.river)))
    return tuple(river + melds + list(flags))


def _context_row(table: Table, player: int) -> list[float]:
    indicators = [0.0] * 34
    dora = [0.0] * 34
    for tid in table.indicators:
        indicators[tid // 4] += 1.0
        dora[next_dora(tid // 4)] += 1.0
    who = table.seats[player]
    scores = [table.scores[(player + offset) % 4] / 25000.0 for offset in range(4)]
    seat = [0.0] * 4
    seat[(player - table.dealer) % 4] = 1.0
    wind = [0.0] * 4
    wind[min(table.kyoku // 4, 3)] = 1.0
    return (
        indicators
        + dora
        + scores
        + [float(table.kyoku), float(table.honba), float(table.sticks), float(table.live)]
        + [1.0 if player == table.dealer else 0.0]
        + seat
        + wind
        + _count(who.river)
        + _count(tid for meld in who.melds for tid in meld.tiles)
        + [1.0 if who.riichi else 0.0]
    )


def _count(tids) -> list[float]:
    row = [0.0] * 34
    for tid in tids:
        row[tid // 4] += 1.0
    return row


def _threat(table: Table, seat: int) -> tuple[float, ...]:
    who = table.seats[seat]
    counts = [0] * 34
    for tid in who.hand:
        counts[tid // 4] += 1
    n_melds = 4 - len(who.melds)
    distance = shanten(counts, n_melds)
    zeros = (float(distance), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if distance != 0:
        return zeros
    locked = _locked(table, seat)
    alive = [kind for kind in range(34) if counts[kind] < 4 and locked[kind] < 4 and _accepts(counts, n_melds, kind)]
    if not alive:
        return zeros
    bits = [0.0] * len(SHAPES)
    best = 0
    for kind in alive:
        for shape in _shapes(counts, n_melds, kind):
            bits[SHAPES.index(shape)] = 1.0
        payment = _ron(table, seat, counts, kind)
        if payment > best:
            best = payment
    return (0.0, *bits, float(len(alive)), best / POINT_UNIT)


def _accepts(counts: list[int], n_melds: int, kind: int) -> bool:
    trial = list(counts)
    trial[kind] += 1
    key = tuple(trial)
    if n_melds == 4 and (is_chiitoitsu(key) or is_kokushi(key)):
        return True
    return bool(decompositions(key, n_melds))


def _shapes(counts: list[int], n_melds: int, kind: int) -> set[str]:
    trial = list(counts)
    trial[kind] += 1
    key = tuple(trial)
    found = set()
    if n_melds == 4 and (is_chiitoitsu(key) or is_kokushi(key)):
        found.add("tanki")
    for pair, melds in decompositions(key, n_melds):
        if pair == kind:
            found.add("tanki")
        for meld in melds:
            if meld[0] == "p" and meld[1] == kind:
                found.add("shanpon")
            if meld[0] != "c" or kind not in (meld[1], meld[1] + 1, meld[1] + 2):
                continue
            offset = kind - meld[1]
            if offset == 1:
                found.add("kanchan")
            elif offset == 0:
                found.add("penchan" if meld[1] % 9 == 6 else "ryanmen")
            else:
                found.add("penchan" if meld[1] % 9 == 0 else "ryanmen")
    return found


def _locked(table: Table, seat: int) -> list[int]:
    counts = [0] * 34
    seen = set()

    def add(tid: int) -> None:
        if tid in seen:
            return
        seen.add(tid)
        counts[tid // 4] += 1

    for tid in table.seats[seat].hand:
        add(tid)
    for item in table.seats:
        for tid in item.river:
            add(tid)
        for meld in item.melds:
            for tid in meld.tiles:
                add(tid)
    for tid in table.indicators:
        add(tid)
    return counts


def _ron(table: Table, seat: int, counts: list[int], kind: int) -> int:
    who = table.seats[seat]
    completed = list(counts)
    completed[kind] += 1
    all_kinds = [index for index, copies in enumerate(completed) for _ in range(copies)]
    aka = sum(1 for tid in who.hand if tid in RED)
    for meld in who.melds:
        for tid in meld.tiles:
            all_kinds.append(tid // 4)
            if tid in RED:
                aka += 1
    opens = tuple(MeldView(meld.kind, tuple(tid // 4 for tid in meld.tiles)) for meld in who.melds)
    ctx = ScoreContext(
        win_kind=kind,
        is_tsumo=False,
        seat_wind=EAST + (seat - table.dealer) % 4,
        round_wind=EAST + table.kyoku // 4,
        riichi=who.riichi or who.double_riichi,
        double_riichi=who.double_riichi,
        dora_indicators=tuple(tid // 4 for tid in table.indicators),
        aka=aka,
        open_melds=opens,
    )
    scored = score_hand(completed, all_kinds, ctx)
    if scored is None:
        return 0
    return ron_points(scored.han, scored.fu, scored.yakuman, seat == table.dealer)
