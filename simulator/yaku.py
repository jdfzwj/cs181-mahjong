"""役的判定。

宝牌、赤宝牌、里宝牌只加番，本身不是役。没有役就不能和。
有役满时不再把普通役和宝牌加进去，役满之间可以复合。
天和、地和可以把任意一张当作和牌张，因此国士、四暗刻、九莲按双倍役满计，再加这一张，共三倍役满。
"""

from __future__ import annotations

from dataclasses import dataclass

from .hand import (
    chuuren_extra,
    decompositions,
    is_chiitoitsu,
    is_kokushi,
    kokushi_thirteen_wait,
)
from .tiles import (
    DRAGONS,
    GREEN,
    HAKU,
    HATSU,
    CHUN,
    WINDS,
    is_simple,
    is_terminal_or_honor,
    next_dora,
)


@dataclass(frozen=True, slots=True)
class MeldView:
    """已经摆出来的面子。kind: chi / pon / daiminkan / ankan / kakan。"""

    kind: str
    tile_kinds: tuple[int, ...]


@dataclass
class ScoreContext:
    win_kind: int
    is_tsumo: bool
    seat_wind: int
    round_wind: int
    riichi: bool = False
    double_riichi: bool = False
    ippatsu: bool = False
    rinshan: bool = False
    chankan: bool = False
    haitei: bool = False
    houtei: bool = False
    tenhou: bool = False
    chiihou: bool = False
    dora_indicators: tuple[int, ...] = ()
    ura_indicators: tuple[int, ...] = ()
    aka: int = 0
    open_melds: tuple[MeldView, ...] = ()
    flexible_win: bool = False


@dataclass
class HandScore:
    yaku: list[tuple[str, int]]
    yakuman: int
    han: int
    fu: int
    dora: int
    limit: str

    @property
    def has_yaku(self) -> bool:
        return self.yakuman > 0 or self.han > 0


def menzen(melds: tuple[MeldView, ...]) -> bool:
    return all(meld.kind == "ankan" for meld in melds)


def _suit(kind: int) -> int:
    return kind // 9 if kind < 27 else -1


def _collect_groups(pair: int, melds, open_melds: tuple[MeldView, ...], win_kind: int, win_on_pair: bool, win_on_meld: int | None, is_tsumo: bool):
    """把暗手拆出来的面子和已经副露的面子合成一份，用来算役和符。"""
    groups = []
    for index, meld in enumerate(melds):
        contains_win = win_on_meld == index
        if meld[0] == "p":
            closed = (not contains_win) or is_tsumo
            groups.append(("pon", meld[1], closed, contains_win))
        else:
            groups.append(("chi", meld[1], True, contains_win))
    groups.append(("pair", pair, True, win_on_pair))
    for meld in open_melds:
        if meld.kind == "chi":
            groups.append(("chi", min(meld.tile_kinds), False, False))
        elif meld.kind == "ankan":
            groups.append(("kan", meld.tile_kinds[0], True, False))
        elif meld.kind in ("daiminkan", "kakan"):
            groups.append(("kan", meld.tile_kinds[0], False, False))
        else:
            groups.append(("pon", meld.tile_kinds[0], False, False))
    return groups


def _fu(groups, ctx: ScoreContext, pinfu: bool) -> int:
    if _is_chiitoi_only(ctx, groups):
        return 25
    fu = 20
    closed_hand = menzen(ctx.open_melds)
    if closed_hand and not ctx.is_tsumo:
        fu += 10
    if ctx.is_tsumo and not pinfu:
        fu += 2
    for kind, a, closed, is_win in groups:
        if kind == "pair":
            if a in DRAGONS:
                fu += 2
            if a == ctx.seat_wind:
                fu += 2
            if a == ctx.round_wind:
                fu += 2
            if is_win and not pinfu:
                fu += 2
        elif kind == "chi":
            if is_win and not pinfu and _wait_fu(a, ctx.win_kind):
                fu += 2
        elif kind == "pon":
            fu += _set_fu(a, kan=False, closed=closed and not (is_win and not ctx.is_tsumo))
        elif kind == "kan":
            fu += _set_fu(a, kan=True, closed=closed)
    fu = ((fu + 9) // 10) * 10
    if not closed_hand and fu == 20:
        fu = 30
    return fu


def _is_chiitoi_only(ctx, groups) -> bool:
    return False


def _set_fu(kind: int, kan: bool, closed: bool) -> int:
    terminal = is_terminal_or_honor(kind)
    if kan:
        base = 16 if terminal else 8
    else:
        base = 4 if terminal else 2
    if closed:
        base *= 2
    return base


def _wait_fu(start: int, win_kind: int) -> bool:
    """坎张，以及 12 听 3、89 听 7，加 2 符。两面不加。"""
    rank = start % 9
    offset = win_kind - start
    if offset == 1:
        return True
    if offset == 0:
        return rank == 6
    if offset == 2:
        return rank == 0
    return False


def _is_ryanmen(start: int, win_kind: int) -> bool:
    """23 听 1 或 4 都算两面。只有 12 听 3、89 听 7 是边张。"""
    rank = start % 9
    offset = win_kind - start
    if offset == 0:
        return rank != 6
    if offset == 2:
        return rank != 0
    return False


def _pinfu(groups, ctx: ScoreContext) -> bool:
    if not menzen(ctx.open_melds):
        return False
    chis = [g for g in groups if g[0] == "chi"]
    if len(chis) != 4:
        return False
    pair = next(g for g in groups if g[0] == "pair")
    if pair[1] in DRAGONS or pair[1] == ctx.seat_wind or pair[1] == ctx.round_wind:
        return False
    if pair[3]:
        return False
    return any(g[3] and _is_ryanmen(g[1], ctx.win_kind) for g in chis)


def _standard_yaku(groups, ctx: ScoreContext) -> list[tuple[str, int]]:
    yaku = []
    closed = menzen(ctx.open_melds)
    chis = [g for g in groups if g[0] == "chi"]
    pons = [g for g in groups if g[0] in ("pon", "kan")]
    pair = next(g for g in groups if g[0] == "pair")
    if ctx.double_riichi and closed:
        yaku.append(("两立直", 2))
    elif ctx.riichi and closed:
        yaku.append(("立直", 1))
    if ctx.ippatsu and closed and not ctx.rinshan:
        yaku.append(("一发", 1))
    if ctx.is_tsumo and closed and not ctx.chankan:
        yaku.append(("门前清自摸和", 1))
    pinfu = _pinfu(groups, ctx)
    if pinfu:
        yaku.append(("平和", 1))
    if _iipeikou(chis) and closed and not _ryanpeikou(chis):
        yaku.append(("一杯口", 1))
    if _ryanpeikou(chis) and closed:
        yaku.append(("二杯口", 3))
    if _tanyao(groups):
        yaku.append(("断幺九", 1))
    yaku.extend(_yakuhai(pair, pons, ctx))
    if ctx.rinshan:
        yaku.append(("岭上开花", 1))
    if ctx.chankan:
        yaku.append(("抢杠", 1))
    if ctx.haitei and ctx.is_tsumo and not ctx.rinshan:
        yaku.append(("海底摸月", 1))
    if ctx.houtei and not ctx.is_tsumo:
        yaku.append(("河底捞鱼", 1))
    if len(pons) == 4:
        yaku.append(("对对和", 2))
    if _sanankou(groups) == 3:
        yaku.append(("三暗刻", 2))
    if _sanshoku_doukou(pons):
        yaku.append(("三色同刻", 2))
    kans = [m for m in ctx.open_melds if m.kind in ("ankan", "daiminkan", "kakan")]
    if len(kans) == 3:
        yaku.append(("三杠子", 2))
    if _shousangen(pons, pair):
        yaku.append(("小三元", 2))
    if _honroutou(groups):
        yaku.append(("混老头", 2))
    chanta = _chanta(groups, honors=True)
    junchan = _chanta(groups, honors=False)
    if junchan:
        yaku.append(("纯全带幺九", 3 if closed else 2))
    elif chanta:
        yaku.append(("混全带幺九", 2 if closed else 1))
    if _ittsuu(chis):
        yaku.append(("一气通贯", 2 if closed else 1))
    if _sanshoku_doujun(chis):
        yaku.append(("三色同顺", 2 if closed else 1))
    flush = _flush(groups)
    if flush == "chin":
        yaku.append(("清一色", 6 if closed else 5))
    elif flush == "hon":
        yaku.append(("混一色", 3 if closed else 2))
    return yaku


def _iipeikou(chis) -> bool:
    starts = [g[1] for g in chis]
    return any(starts.count(s) >= 2 for s in set(starts))


def _ryanpeikou(chis) -> bool:
    if len(chis) != 4:
        return False
    counts: dict[int, int] = {}
    for _, start, _, _ in chis:
        counts[start] = counts.get(start, 0) + 1
    return sorted(counts.values()) in ([2, 2], [4])


def _tanyao(groups) -> bool:
    for kind, a, _, _ in groups:
        if kind == "chi":
            if any(not is_simple(a + i) for i in range(3)):
                return False
        elif not is_simple(a):
            return False
    return True


def _yakuhai(pair, pons, ctx: ScoreContext):
    found = []
    dragons = {HAKU: "役牌白", HATSU: "役牌发", CHUN: "役牌中"}
    for _, kind, _, _ in pons:
        if kind == ctx.round_wind:
            found.append(("役牌场风", 1))
        if kind == ctx.seat_wind and kind != ctx.round_wind:
            found.append(("役牌自风", 1))
        elif kind == ctx.seat_wind and kind == ctx.round_wind:
            found.append(("役牌自风", 1))
        if kind in dragons:
            found.append((dragons[kind], 1))
    return found


def _sanankou(groups) -> int:
    n = 0
    for kind, _, closed, _ in groups:
        if kind in ("pon", "kan") and closed:
            n += 1
    return n


def _sanshoku_doukou(pons) -> bool:
    by_rank = {}
    for _, kind, _, _ in pons:
        if kind >= 27:
            continue
        by_rank.setdefault(kind % 9, set()).add(kind // 9)
    return any(len(suits) == 3 for suits in by_rank.values())


def _shousangen(pons, pair) -> bool:
    dragon_sets = {kind for _, kind, _, _ in pons if kind in DRAGONS}
    return len(dragon_sets) == 2 and pair[1] in DRAGONS and pair[1] not in dragon_sets


def _honroutou(groups) -> bool:
    for kind, a, _, _ in groups:
        if kind == "chi":
            return False
        if not is_terminal_or_honor(a):
            return False
    return True


def _chanta(groups, honors: bool) -> bool:
    if not groups:
        return False
    for kind, a, _, _ in groups:
        if kind == "chi":
            ranks = {a % 9, (a + 1) % 9, (a + 2) % 9}
            if 0 not in ranks and 8 not in ranks:
                return False
            if not honors and a >= 27:
                return False
        else:
            if honors:
                if not is_terminal_or_honor(a):
                    return False
            else:
                if a >= 27 or a % 9 not in (0, 8):
                    return False
    return True


def _ittsuu(chis) -> bool:
    by_suit = {}
    for _, start, _, _ in chis:
        by_suit.setdefault(start // 9, set()).add(start % 9)
    return any({0, 3, 6} <= ranks for ranks in by_suit.values())


def _sanshoku_doujun(chis) -> bool:
    by_rank = {}
    for _, start, _, _ in chis:
        by_rank.setdefault(start % 9, set()).add(start // 9)
    return any(len(suits) == 3 for suits in by_rank.values())


def _flush(groups) -> str | None:
    suits = set()
    honor = False
    for kind, a, _, _ in groups:
        tiles = (a, a + 1, a + 2) if kind == "chi" else (a,)
        for tile in tiles:
            if tile >= 27:
                honor = True
            else:
                suits.add(tile // 9)
    if len(suits) != 1:
        return None
    return "hon" if honor else "chin"


def _dora_han(all_kinds: list[int], ctx: ScoreContext) -> int:
    han = ctx.aka
    for indicator in ctx.dora_indicators:
        target = next_dora(indicator)
        han += sum(1 for kind in all_kinds if kind == target)
    if ctx.riichi or ctx.double_riichi:
        for indicator in ctx.ura_indicators:
            target = next_dora(indicator)
            han += sum(1 for kind in all_kinds if kind == target)
    return han


def _yakuman_flags(counts, open_melds, groups, ctx: ScoreContext) -> list[tuple[str, int]]:
    found = []
    closed = menzen(open_melds)
    if ctx.tenhou:
        found.append(("天和", 1))
    if ctx.chiihou:
        found.append(("地和", 1))
    if closed and not open_melds and is_kokushi(counts):
        thirteen = ctx.flexible_win or kokushi_thirteen_wait(_without(counts, ctx.win_kind))
        if thirteen:
            found.append(("国士无双十三面", 2))
        else:
            found.append(("国士无双", 1))
    ankou = _sanankou(groups) if groups else 0
    pons = [g for g in groups if g[0] in ("pon", "kan")] if groups else []
    pair = next((g for g in groups if g[0] == "pair"), None) if groups else None
    if closed and ankou == 4 and pair is not None:
        tanki = ctx.flexible_win or pair[3]
        if tanki:
            found.append(("四暗刻单骑", 2))
        else:
            found.append(("四暗刻", 1))
    if pair is not None and _daisangen(pons):
        found.append(("大三元", 1))
    if pair is not None and _daisuushii(pons):
        found.append(("大四喜", 2))
    elif pair is not None and _shousuushii(pons, pair):
        found.append(("小四喜", 1))
    if _tsuuiisou(groups):
        found.append(("字一色", 1))
    if _chinroutou(groups):
        found.append(("清老头", 1))
    if _ryuuiisou(groups):
        found.append(("绿一色", 1))
    kans = [m for m in open_melds if m.kind in ("ankan", "daiminkan", "kakan")]
    if len(kans) == 4:
        found.append(("四杠子", 1))
    extra = chuuren_extra(counts) if closed and not open_melds else None
    if extra is not None:
        junsei = ctx.flexible_win or ctx.win_kind == extra
        if junsei:
            found.append(("纯正九莲宝灯", 2))
        else:
            found.append(("九莲宝灯", 1))
    return found


def _without(counts, kind: int) -> tuple[int, ...]:
    bag = list(counts)
    if bag[kind] > 0:
        bag[kind] -= 1
    return tuple(bag)


def _daisangen(pons) -> bool:
    return {kind for _, kind, _, _ in pons if kind in DRAGONS} == set(DRAGONS)


def _daisuushii(pons) -> bool:
    return {kind for _, kind, _, _ in pons if kind in WINDS} == set(WINDS)


def _shousuushii(pons, pair) -> bool:
    winds = {kind for _, kind, _, _ in pons if kind in WINDS}
    return len(winds) == 3 and pair[1] in WINDS and pair[1] not in winds


def _tsuuiisou(groups) -> bool:
    if not groups:
        return False
    for kind, a, _, _ in groups:
        if kind == "chi" or a < 27:
            return False
    return True


def _chinroutou(groups) -> bool:
    if not groups:
        return False
    for kind, a, _, _ in groups:
        if kind == "chi" or a >= 27 or a % 9 not in (0, 8):
            return False
    return True


def _ryuuiisou(groups) -> bool:
    if not groups:
        return False
    for kind, a, _, _ in groups:
        tiles = (a, a + 1, a + 2) if kind == "chi" else (a,)
        if any(tile not in GREEN for tile in tiles):
            return False
    return True


def _limit_name(yakuman: int, han: int, fu: int) -> str:
    if yakuman >= 2:
        return "双倍役满" if yakuman == 2 else f"{yakuman}倍役满"
    if yakuman == 1:
        return "役满"
    if han >= 13:
        return "累计役满"
    if han >= 11:
        return "三倍满"
    if han >= 8:
        return "倍满"
    if han >= 6:
        return "跳满"
    if han >= 5 or (han == 4 and fu >= 40) or (han == 3 and fu >= 70):
        return "满贯"
    return ""


def score_hand(concealed_counts, all_kinds: list[int], ctx: ScoreContext) -> HandScore | None:
    """在所有拆法里取点数最高的一种。没有役则返回 None。"""
    n_open = len(ctx.open_melds)
    n_melds = 4 - n_open
    counts = tuple(concealed_counts)
    candidates: list[HandScore] = []

    def push(yaku_list, yakuman_list, fu, dora):
        if yakuman_list:
            names = {}
            total = 0
            for name, mult in yakuman_list:
                names[name] = max(names.get(name, 0), mult)
                total += mult
            # 同名只留倍数高的那条，避免单骑和普通四暗刻叠在一起
            cleaned = list(names.items())
            total = sum(v for _, v in cleaned)
            han = 13 * total
            candidates.append(HandScore(cleaned, total, han, 0, 0, _limit_name(total, han, 0)))
            return
        han = sum(v for _, v in yaku_list) + dora
        if han <= 0 or not yaku_list:
            return
        shown = list(yaku_list)
        if dora:
            shown.append(("宝牌", dora))
        candidates.append(HandScore(shown, 0, han, fu, dora, _limit_name(0, han, fu)))

    yakuman_base = []
    if n_open == 0 and is_kokushi(counts):
        yakuman_base = _yakuman_flags(counts, ctx.open_melds, [], ctx)
        push([], yakuman_base, 0, 0)
    if n_open == 0 and is_chiitoitsu(counts):
        yaku = []
        if ctx.double_riichi:
            yaku.append(("两立直", 2))
        elif ctx.riichi:
            yaku.append(("立直", 1))
        if ctx.ippatsu and not ctx.rinshan:
            yaku.append(("一发", 1))
        if ctx.is_tsumo:
            yaku.append(("门前清自摸和", 1))
        if ctx.haitei and ctx.is_tsumo and not ctx.rinshan:
            yaku.append(("海底摸月", 1))
        if ctx.houtei and not ctx.is_tsumo:
            yaku.append(("河底捞鱼", 1))
        if ctx.tenhou or ctx.chiihou or all(n == 0 or i >= 27 for i, n in enumerate(counts)):
            yakuman = []
            if ctx.tenhou:
                yakuman.append(("天和", 1))
            if ctx.chiihou:
                yakuman.append(("地和", 1))
            if all(n == 0 or i >= 27 for i, n in enumerate(counts)):
                yakuman.append(("字一色", 1))
            push([], yakuman, 0, 0)
        else:
            yaku.append(("七对子", 2))
            if all(is_terminal_or_honor(i) or n == 0 for i, n in enumerate(counts)):
                yaku.append(("混老头", 2))
            suits = {i // 9 for i, n in enumerate(counts) if n and i < 27}
            honors = any(n and i >= 27 for i, n in enumerate(counts))
            if len(suits) == 1 and not honors:
                yaku.append(("清一色", 6))
            elif len(suits) == 1 and honors:
                yaku.append(("混一色", 3))
            push(yaku, [], 25, _dora_han(all_kinds, ctx))

    for pair, melds in decompositions(counts, n_melds):
        placements = []
        if pair == ctx.win_kind:
            placements.append((True, None))
        for index, meld in enumerate(melds):
            kinds = (meld[1],) if meld[0] == "p" else (meld[1], meld[1] + 1, meld[1] + 2)
            if ctx.win_kind in kinds:
                placements.append((False, index))
        if ctx.flexible_win:
            placements = [(True, None)]
            for index, meld in enumerate(melds):
                placements.append((False, index))
        seen = set()
        for win_on_pair, win_on_meld in placements:
            key = (win_on_pair, win_on_meld)
            if key in seen:
                continue
            seen.add(key)
            groups = _collect_groups(pair, melds, ctx.open_melds, ctx.win_kind, win_on_pair, win_on_meld, ctx.is_tsumo)
            yakuman = _yakuman_flags(counts, ctx.open_melds, groups, ctx)
            if yakuman:
                push([], yakuman, 0, 0)
                continue
            yaku = _standard_yaku(groups, ctx)
            pinfu = any(name == "平和" for name, _ in yaku)
            fu = 25 if False else _fu(groups, ctx, pinfu)
            push(yaku, [], fu, _dora_han(all_kinds, ctx))

    if not candidates:
        return None
    return max(candidates, key=lambda item: (_points_key(item), item.han, item.fu))


def _points_key(item: HandScore) -> int:
    from .score import basic_points

    return basic_points(item.han, item.fu, item.yakuman)


def is_double_yakuman_ron_bypass(score: HandScore | None) -> bool:
    """振听也能荣和的四种双倍役满。"""
    if score is None:
        return False
    names = {name for name, _ in score.yaku}
    return bool(names & {"国士无双十三面", "四暗刻单骑", "大四喜", "纯正九莲宝灯"})
