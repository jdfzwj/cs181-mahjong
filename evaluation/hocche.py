"""实战何切。基准按场况单独定，不把 expectimax 的选择当作答案。"""

from __future__ import annotations

from riichienv import GameRule, HandEvaluator, RiichiEnv
from riichienv.convert import mjai_to_tid, tid_to_mjai

from decision import Expectimax, Greedy, TurnView
from decision.lookahead import ukeire
from decision.shanten import shanten
from simulator.position import Discard, Player, Position, River, replay_discards
from simulator.tiles import Tile, counts_of


def pose(hand: str, rivers: dict[int, str] | None = None, riichi: tuple[int, ...] = (),
         dora: str | None = None, scores=None, kyoku: int = 0, wall: int | None = None) -> Position:
    """何切题只有局部信息。由引擎产生本家弃牌候选，题设覆盖公开场况。"""
    pool = [Tile(uid) for uid in range(136)]

    def take(token):
        tile = Tile(mjai_to_tid(token.replace("*", "r")))
        for i, candidate in enumerate(pool):
            if (candidate.kind, candidate.aka) == (tile.kind, tile.aka):
                return pool.pop(i)
        raise ValueError(f"题设中 {token} 超出牌数")

    players = [Player(riichi=seat in riichi) for seat in range(4)]
    tiles = [take(token) for token in hand.split()]
    if len(tiles) != 14:
        raise ValueError(f"手牌是 {len(tiles)} 张")
    players[0].hand = tiles
    for seat, spec in (rivers or {}).items():
        river = [River(take(token)) for token in spec.split()]
        if river and seat in riichi:
            river[-1].riichi = True
        players[seat].river = river
    marker = take(dora) if dora else pool[-1]
    scores = list(scores) if scores is not None else [25000] * 4
    live = wall if wall is not None else 69 - sum(len(p.river) for p in players)
    env = RiichiEnv(rule=GameRule.default_mjsoul())
    env.apply_event({"type": "start_game"})
    env.apply_event({
        "type": "start_kyoku", "bakaze": "ESWN"[kyoku // 4], "kyoku": kyoku % 4 + 1,
        "oya": 0, "honba": 0, "kyotaku": len(riichi), "scores": scores,
        "dora_marker": marker.mjai(), "tehais": [[t.mjai() for t in tiles[:-1]]] + [["?"] * 13] * 3,
    })
    env.apply_event({"type": "tsumo", "actor": 0, "pai": tiles[-1].mjai()})
    actions = [
        Discard(t.uid, a.riichi) for a in replay_discards(env.get_observation(0))
        for t in tiles if t.mjai() == tid_to_mjai(a.uid) and (not a.riichi or live >= 4)
    ]
    return Position(0, players, scores, 0, kyoku, 0, len(riichi), [marker], live, actions, tiles[-1].uid)


def _view(game: Position) -> TurnView:
    return TurnView(game, 0, game.discards)


def _name(game: Position, action) -> str:
    tile = next(tile for tile in game.players[0].hand if tile.uid == action.uid)
    return tile.name() + (" 立直" if action.riichi else "")


def _ryanmen(kinds: set[int]) -> bool:
    for kind in kinds:
        if kind < 27 and kind % 9 <= 5 and kind + 3 in kinds:
            return True
    return False


def _waits_of(counts: list[int]) -> set[int]:
    tiles = [k * 4 + n for k, count in enumerate(counts) for n in range(count)]
    return set(HandEvaluator(tiles).get_waits())


def _good_mass(game: Position, action) -> float:
    hand = [tile for tile in game.players[0].hand if tile.uid != action.uid]
    counts = counts_of(hand)
    distance = shanten(counts)
    if distance <= 0:
        return 8.0 if _ryanmen(_waits_of(counts)) else 1.0
    kind = next(tile.kind for tile in game.players[0].hand if tile.uid == action.uid)
    total, mask = ukeire(game, hand, kind)
    if distance > 1:
        return float(total)
    mass = 0.0
    for accept, copies in enumerate(mask):
        if copies <= 0:
            continue
        counts[accept] += 1
        ready = _waits_of(counts) if sum(counts) == 13 else set()
        counts[accept] -= 1
        mass += copies * (1.0 if _ryanmen(ready) else 0.25)
    return mass


def _candidates(game: Position, view: TurnView):
    rows = []
    for action in view.actions:
        if action.riichi:
            continue
        core = view._core_of(action)
        rows.append((action, core["distance"], view._ukeire(action), core["loss"], _good_mass(game, action)))
    return rows


CASES = [
    ("牌效", "完整的一万到九万再加对子和搭子", "1m 2m 3m 4m 5m 6m 7m 8m 9m 2p 2p 3s 5s 7s", {}, (), None, None, 0),
    ("牌效", "顺子和对子已经够，多一张九索", "2m 3m 4m 5m 6m 7m 3p 4p 5p 6s 7s 9s E E", {}, (), None, None, 0),
    ("牌效", "两面搭子旁边多一张孤张", "3m 4m 5m 6m 7m 2p 3p 4p 5p 6p 4s 5s 6s 9m", {}, (), None, None, 0),
    ("牌效", "七对倾向，拆掉单张字", "2m 2m 5m 5m 8m 8m 3p 3p 6p 6p 4s 4s E W", {}, (), None, None, 0),
    ("牌效", "杯口旁边多一张九索", "2m 2m 3m 3m 4m 4m 6p 7p 8p 3s 4s 5s 6s 9s", {}, (), None, None, 0),
    ("牌效", "役牌对子已经够，孤张北是多余的", "2m 3m 4m 5m 6m 7m 3p 4p 6s 7s 8s P P N", {}, (), None, None, 0),
    ("好型", "复合形里直接听两面", "2m 3m 4m 4m 5m 6m 7m 3p 4p 5p 3s 4s 5s 7s", {}, (), None, None, 0),
    ("好型", "四五六万重复，拆掉比较不容易做出两面", "3m 4m 5m 5m 6m 7m 2p 2p 5p 6p 7p 3s 4s 6s", {}, (), None, None, 0),
    ("好型", "索子一连串，边张进张多但愚形", "2m 3m 4m 6p 7p 8p 2s 3s 4s 5s 6s 7s 8s 9s", {}, (), None, None, 0),
    ("好型", "对子很多，拆对子进张广，留对子才能两面", "3m 3m 4m 5m 6m 7m 4p 4p 5p 6p 2s 2s 3s 4s", {}, (), None, None, 0),
    ("立直", "没有役的两面，应该立直", "1m 2m 3m 9m 9m 2p 3p 7p 7p 7p 6s 7s 8s 1s", {}, (), None, None, 0),
    ("立直", "没有役的嵌张，仍然只能靠立直荣和", "1m 2m 3m 7m 9m 9m 4p 6p 2s 3s 4s 6s 7s 8s", {}, (), None, None, 0),
    ("立直", "断幺两面，东场没人立直", "2m 3m 4m 5m 6m 7m 2p 3p 4p 5p 5p 6s 7s 9s", {}, (), None, None, 0),
    ("默听", "断幺两面，对家已经立直，打现物会拆听", "2m 3m 4m 5m 6m 7m 2p 3p 4p 5p 5p 6s 7s 9s", {1: "1m 9m 1p 9p 1s 9s E S W 4m"}, (1,), None, [25000, 25000, 25000, 25000], 0),
    ("默听", "南场领先，白已经是刻子", "2m 3m 4m 5m 6m 7m 2p 3p P P P 4s 5s 9m", {}, (), None, [42000, 20000, 20000, 20000], 4),
    ("默听", "平和断幺，牌山已经不多", "2m 3m 4m 5m 6m 7m 3p 4p 5p 6s 7s 8s 2s 9p", {}, (), None, None, 5, 8),
    ("防守", "对家立直，手里有他的现物", "2m 3m 4m 5m 6m 7m 8m 2p 3p 4p 6p 4s 5s 6s", {1: "9m 8m 1p 2p 7p 8p 1s 9s E N 6p"}, (1,), None, None, 0),
    ("防守", "两家立直，现物是字牌", "3m 4m 5m 6m 7m 2p 3p 4p 5p 3s 4s 5s E W", {1: "1m 2m 9m 8p 9p 2s 8s S N W"}, (1,), None, None, 0),
    ("防守", "现物只有三张进张，宽两面有八张", "2m 3m 4m 5m 6m 7m 4p 5p 6p 3s 4s 5s 8s 1m", {2: "9p 9s E S W P F C 1m"}, (2,), None, None, 0),
    ("宝牌", "宝牌是五索，拆五索还是拆孤张", "2m 3m 4m 5m 6m 7m 3p 4p 5p 5s 5s 6s 7s 9m", {}, (), "4s", None, 0),
    ("宝牌", "赤五在顺子里，旁边有一张普通五", "2m 3m 4m 5m* 6m 7m 2p 3p 4p 6s 7s 8s 9s E", {}, (), "4m", None, 0),
    ("宝牌", "宝牌对子，拆开会掉两张宝牌", "2m 3m 4m 6p 6p 7p 8p 3s 4s 5s 6s 7s 9m 1p", {}, (), "5p", None, 0),
]


def _plain(game, action) -> str:
    return _name(game, action).replace(" 立直", "")


def _best_rows(rows, key):
    floor = min(row[1] for row in rows)
    pool = [row for row in rows if row[1] == floor]
    best = max(key(row) for row in pool)
    return [row for row in pool if key(row) == best]


def main() -> None:
    greedy = Greedy()
    search = Expectimax()
    tile_hit = {"贪心": {}, "搜索": {}}
    riichi_hit = {"贪心": {}, "搜索": {}}
    tile_n = {}
    riichi_n = {}
    lines = []
    for row in CASES:
        group, title, hand, rivers, riichi, dora, scores, kyoku = row[:8]
        game = pose(hand, rivers, riichi, dora, scores, kyoku, row[8] if len(row) > 8 else None)
        view = _view(game)
        rows = _candidates(game, view)
        wanted = _best_rows(rows, (lambda row: row[4]) if group == "好型" else (lambda row: row[2]))
        names = {_plain(game, row[0]) for row in wanted}
        choices = {"贪心": greedy.choose(view), "搜索": search.choose(view)}
        tile_n[group] = tile_n.get(group, 0) + 1
        marks = []
        for name, action in choices.items():
            ok = _plain(game, action) in names
            tile_hit[name][group] = tile_hit[name].get(group, 0) + ok
            marks.append(f"{name}{'同牌' if ok else '换牌'} {_name(game, action)}")
        line = f"{group} {title} 基准 {'/'.join(sorted(names))} " + " ".join(marks)
        if group in ("立直", "默听"):
            expect = group == "立直"
            riichi_n[group] = riichi_n.get(group, 0) + 1
            flags = []
            for name, action in choices.items():
                ok = action.riichi == expect
                riichi_hit[name][group] = riichi_hit[name].get(group, 0) + ok
                flags.append(f"{name}{'立了' if action.riichi else '没立'}")
            line += " 期望" + ("立直" if expect else "默听") + " " + " ".join(flags)
        lines.append(line)
        if any(_plain(game, action) not in names for action in choices.values()):
            shown = []
            for action, distance, useful, loss, mass in sorted(rows, key=lambda row: (row[1], -row[2]))[:4]:
                shown.append(f"{_plain(game, action)} 向听{distance} 进张{useful} 危险{loss:.0f} 好型{mass:.1f} 值{view._value(action):.0f}")
            lines.append("  " + " | ".join(shown))
    print("\n".join(lines))
    print()
    for name in ("贪心", "搜索"):
        parts = [f"{group} {tile_hit[name].get(group, 0)}/{count}" for group, count in tile_n.items()]
        correct = sum(tile_hit[name].values())
        print(f"{name}切牌 {' '.join(parts)} 合计 {correct}/{sum(tile_n.values())}")
    print()
    for name in ("贪心", "搜索"):
        parts = [f"{group} {riichi_hit[name].get(group, 0)}/{count}" for group, count in riichi_n.items()]
        correct = sum(riichi_hit[name].values())
        print(f"{name}立直 {' '.join(parts)} 合计 {correct}/{sum(riichi_n.values())}")


if __name__ == "__main__":
    main()
