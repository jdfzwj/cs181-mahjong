"""一局牌的流程。

四人段位场：有食断、有后付、禁止食替、一家必须有役才能和。
暗杠立刻翻杠宝牌，明杠和加杠在打出岭上牌或岭上开花时翻。
多家荣和都算，供托和本场棒只给离放铳者最近的那一家。
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

from .hand import is_agari_shape, is_kokushi, waits
from .score import ron_points, split_half, tsumo_points
from .tiles import (
    DRAGONS,
    EAST,
    TERMINALS_HONORS,
    WINDS,
    Tile,
    aka_count,
    build_wall,
    counts_of,
    is_terminal_or_honor,
)
from .yaku import HandScore, MeldView, ScoreContext, is_double_yakuman_ron_bypass, menzen, score_hand

KAN_KINDS = ("ankan", "daiminkan", "kakan")


@dataclass(frozen=True, slots=True)
class Tsumo:
    pass


@dataclass(frozen=True, slots=True)
class Ron:
    pass


@dataclass(frozen=True, slots=True)
class Kyuushu:
    pass


@dataclass(frozen=True, slots=True)
class Pass:
    pass


@dataclass(frozen=True, slots=True)
class Discard:
    uid: int
    riichi: bool = False


@dataclass(frozen=True, slots=True)
class Pon:
    uids: tuple[int, int]


@dataclass(frozen=True, slots=True)
class Chi:
    uids: tuple[int, int]


@dataclass(frozen=True, slots=True)
class Daiminkan:
    uids: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Ankan:
    kind: int


@dataclass(frozen=True, slots=True)
class Kakan:
    uid: int


@dataclass
class Meld:
    kind: str
    tiles: list[Tile]
    from_player: int | None = None

    def view(self) -> MeldView:
        return MeldView(self.kind, tuple(tile.kind for tile in self.tiles))


@dataclass
class River:
    tile: Tile
    riichi: bool = False
    called: bool = False


@dataclass
class Player:
    hand: list[Tile] = field(default_factory=list)
    melds: list[Meld] = field(default_factory=list)
    river: list[River] = field(default_factory=list)
    riichi: bool = False
    double_riichi: bool = False
    ippatsu: bool = False
    riichi_furiten: bool = False
    temp_furiten: bool = False
    first_action: bool = True
    discard_forbid: set[int] = field(default_factory=set)
    sets: set[int] = field(default_factory=set)
    pao: tuple[str, int] | None = None


@dataclass
class WinRecord:
    winner: int
    loser: int | None
    score: HandScore
    received: int


@dataclass
class HandResult:
    kind: str
    reason: str
    wins: list[WinRecord]
    tenpai: list[bool]
    nagashi: list[bool]


class Game:
    def __init__(
        self,
        scores: list[int] | None = None,
        sticks: int = 0,
        kyoku: int = 0,
        honba: int = 0,
        dealer: int = 0,
        rng: random.Random | None = None,
        wall: list[Tile] | None = None,
    ):
        if scores is None:
            scores = [25000, 25000, 25000, 25000]
        self.scores = scores
        self.sticks = sticks
        self.kyoku = kyoku
        self.honba = honba
        self.dealer = dealer
        self.rng = rng or random.Random()
        self.players = [Player() for _ in range(4)]
        self.phase = "turn"
        self.current = dealer
        self.can_tsumo = True
        self.finished = False
        self.result: HandResult | None = None
        self.calls_happened = False
        self.last_draw: Tile | None = None
        self.haitei_draw = False
        self.houtei_discard = False
        self.rinshan = False
        self.pao_rinshan_exempt = False
        self.pending_riichi: tuple[int, bool] | None = None
        self.pending_tile: Tile | None = None
        self.pending_kan: tuple | None = None
        self.responses: dict[int, object] = {}
        self.n_dora = 1
        self.pending_kandora = False
        self.log: list[str] = []
        self.mjai: list[dict] = []
        self._score_at_start = self.scores[:]
        self._sticks_at_start = sticks
        source = wall if wall is not None else build_wall(self.rng)
        if len(source) != 136:
            raise ValueError("牌山必须是 136 张")
        self.live: deque[Tile] = deque(source[:122])
        self.dead: list[Tile] = list(source[122:136])
        self._deal()

    def _deal(self) -> None:
        for _ in range(13):
            for offset in range(4):
                self.players[(self.dealer + offset) % 4].hand.append(self.live.popleft())
        self._draw(self.dealer, first=True)

    def _draw(self, player: int, first: bool = False) -> None:
        if not self.live:
            self._exhaustive()
            return
        self.haitei_draw = len(self.live) == 1
        tile = self.live.popleft()
        self.players[player].hand.append(tile)
        self.last_draw = tile
        self.current = player
        self.phase = "turn"
        self.can_tsumo = True
        self.rinshan = False
        self.houtei_discard = False
        if not first:
            self.players[player].temp_furiten = False
            self.mjai.append({"type": "tsumo", "actor": player, "pai": tile.mjai()})

    def actors(self) -> list[int]:
        if self.finished:
            return []
        if self.phase == "turn":
            return [self.current]
        return [p for p in self._after(self.current) if p not in self.responses]

    def legal_actions(self, player: int) -> list:
        if self.finished or player not in self.actors():
            return []
        if self.phase == "turn":
            return self._turn_actions(player)
        if self.phase == "chankan":
            return self._chankan_actions(player)
        return self._call_actions(player)

    def act(self, player: int, action) -> None:
        legal = self.legal_actions(player)
        if action not in legal:
            names = [type(item).__name__ for item in legal]
            raise ValueError(f"玩家 {player} 不能在现在执行 {action!r}，合法动作是 {names}")
        if self.phase == "turn":
            self._act_turn(player, action)
        elif self.phase == "chankan":
            self.responses[player] = action
            self._maybe_resolve_chankan()
        else:
            self.responses[player] = action
            self._maybe_resolve_calls()

    def deltas(self) -> list[int]:
        return [self.scores[i] - self._score_at_start[i] for i in range(4)]

    def _turn_actions(self, player: int) -> list:
        who = self.players[player]
        actions: list = []
        if self.can_tsumo and self._score_tsumo(player) is not None:
            actions.append(Tsumo())
        if self._can_kyuushu(player):
            actions.append(Kyuushu())
        if self.can_tsumo and not who.riichi:
            actions.extend(self._kakan_actions(who))
            actions.extend(self._ankan_actions(who))
        elif self.can_tsumo and who.riichi:
            actions.extend(self._riichi_ankan_actions(who))
        actions.extend(self._discard_actions(who))
        return actions

    def _discard_actions(self, who: Player) -> list:
        actions = []
        if who.riichi:
            if self.last_draw is None:
                return actions
            actions.append(Discard(self.last_draw.uid, False))
            return actions
        seen = set()
        for tile in who.hand:
            if tile.kind in who.discard_forbid:
                continue
            key = (tile.kind, tile.aka)
            if key in seen:
                continue
            seen.add(key)
            actions.append(Discard(tile.uid, False))
            if self._can_riichi_with(who, tile):
                actions.append(Discard(tile.uid, True))
        return actions

    def _can_riichi_with(self, who: Player, tile: Tile) -> bool:
        if who.riichi or not menzen(tuple(meld.view() for meld in who.melds)):
            return False
        if self.scores[self.players.index(who)] < 1000 or len(self.live) < 4:
            return False
        if not self.can_tsumo:
            return False
        left = [item for item in who.hand if item.uid != tile.uid]
        return bool(waits(left, 4 - len(who.melds)))

    def _can_kyuushu(self, player: int) -> bool:
        who = self.players[player]
        if self.calls_happened or not who.first_action or not self.can_tsumo:
            return False
        kinds = {tile.kind for tile in who.hand if tile.kind in TERMINALS_HONORS}
        return len(kinds) >= 9

    def _kakan_actions(self, who: Player) -> list:
        actions = []
        for meld in who.melds:
            if meld.kind != "pon":
                continue
            kind = meld.tiles[0].kind
            for tile in who.hand:
                if tile.kind == kind:
                    actions.append(Kakan(tile.uid))
                    break
        return actions

    def _ankan_actions(self, who: Player) -> list:
        counts: dict[int, int] = {}
        for tile in who.hand:
            counts[tile.kind] = counts.get(tile.kind, 0) + 1
        return [Ankan(kind) for kind, n in counts.items() if n == 4]

    def _riichi_ankan_actions(self, who: Player) -> list:
        if self.last_draw is None:
            return []
        kind = self.last_draw.kind
        if sum(1 for tile in who.hand if tile.kind == kind) != 4:
            return []
        before = [tile for tile in who.hand if tile.uid != self.last_draw.uid]
        if sum(1 for tile in before if tile.kind == kind) != 3:
            return []
        n_melds = 4 - len(who.melds)
        old = waits(before, n_melds)
        removed = 0
        after = []
        for tile in before:
            if tile.kind == kind and removed < 3:
                removed += 1
                continue
            after.append(tile)
        if waits(after, n_melds - 1) != old:
            return []
        return [Ankan(kind)]

    def _act_turn(self, player: int, action) -> None:
        who = self.players[player]
        if isinstance(action, Tsumo):
            self._win_tsumo(player)
            return
        if isinstance(action, Kyuushu):
            self._abort("九种九牌")
            return
        if isinstance(action, Ankan):
            if self._kan_aborts(player):
                self._abort("四杠散了")
                return
            self._break_ippatsu()
            self.pending_kan = ("ankan", action.kind, player)
            self.phase = "chankan"
            self.responses = {}
            self._autopass_chankan()
            self._maybe_resolve_chankan()
            return
        if isinstance(action, Kakan):
            if self._kan_aborts(player):
                self._abort("四杠散了")
                return
            self._break_ippatsu()
            tile = self._take(who, action.uid)
            self.pending_kan = ("kakan", tile, player)
            self.phase = "chankan"
            self.responses = {}
            self._autopass_chankan()
            self._maybe_resolve_chankan()
            return
        if isinstance(action, Discard):
            self._discard(player, action)
            return
        raise ValueError(f"无法处理 {action!r}")

    def _discard(self, player: int, action: Discard) -> None:
        who = self.players[player]
        who.ippatsu = False
        who.discard_forbid = set()
        tsumogiri = self.last_draw is not None and self.last_draw.uid == action.uid
        tile = self._take(who, action.uid)
        if action.riichi:
            self.mjai.append({"type": "reach", "actor": player})
        self.mjai.append({"type": "dahai", "actor": player, "pai": tile.mjai(), "tsumogiri": tsumogiri})
        who.first_action = False
        who.river.append(River(tile, riichi=action.riichi))
        self.pending_tile = tile
        double = len(who.river) == 1 and not self.calls_happened
        self.pending_riichi = (player, double) if action.riichi else None
        self.current = player
        self.houtei_discard = self.haitei_draw and not self.rinshan
        self.rinshan = False
        self.pao_rinshan_exempt = False
        if self.pending_kandora:
            self._reveal_dora()
            self.pending_kandora = False
        self.phase = "call"
        self.responses = {}
        self._autopass_calls()
        self._maybe_resolve_calls()

    def _call_actions(self, player: int) -> list:
        tile = self.pending_tile
        if tile is None:
            return [Pass()]
        who = self.players[player]
        actions: list = [Pass()]
        scored = self._score_ron(player, tile, chankan=False, ankan=False)
        if scored is not None and (not self._furiten(player) or is_double_yakuman_ron_bypass(scored)):
            actions.append(Ron())
        if self.houtei_discard or who.riichi:
            return actions
        if self._pon_choices(who, tile.kind):
            for choice in self._unique_calls(self._pon_choices(who, tile.kind), 2):
                if self._call_has_discard(who, choice, {tile.kind}):
                    actions.append(Pon(choice))
        if self._kan_choices(who, tile.kind):
            for choice in self._unique_calls(self._kan_choices(who, tile.kind), 3):
                actions.append(Daiminkan(choice))
        if player == (self.current + 1) % 4:
            for uids, forbid in self._chi_choices(who, tile):
                if self._call_has_discard(who, uids, forbid):
                    actions.append(Chi(uids))
        return actions

    def _chankan_actions(self, player: int) -> list:
        actions: list = [Pass()]
        if self.pending_kan is None:
            return actions
        kind = self.pending_kan[0]
        if kind == "ankan":
            tile_kind = self.pending_kan[1]
            scored = self._score_ron(player, Tile(tile_kind, False, -1), chankan=True, ankan=True)
        else:
            tile = self.pending_kan[1]
            scored = self._score_ron(player, tile, chankan=True, ankan=False)
        if scored is not None and (not self._furiten(player) or is_double_yakuman_ron_bypass(scored)):
            actions.append(Ron())
        return actions

    def _autopass_calls(self) -> None:
        for player in self._after(self.current):
            actions = self._call_actions(player)
            if actions == [Pass()]:
                self.responses[player] = Pass()

    def _autopass_chankan(self) -> None:
        for player in self._after(self.current):
            actions = self._chankan_actions(player)
            if actions == [Pass()]:
                self.responses[player] = Pass()

    def _maybe_resolve_calls(self) -> None:
        if self.finished or len(self.responses) < 3:
            return
        self._note_passes()
        rons = [p for p, action in self.responses.items() if isinstance(action, Ron)]
        if rons:
            self._cancel_pending_riichi()
            self._settle_rons(rons, self.current, self.pending_tile, chankan=False, ankan=False)
            return
        calls = [(p, action) for p, action in self.responses.items() if isinstance(action, (Pon, Daiminkan))]
        if calls:
            calls.sort(key=lambda item: self._distance(self.current, item[0]))
            self._confirm_pending_riichi()
            if self.finished:
                return
            self._apply_pon_or_kan(calls[0][0], calls[0][1])
            return
        chi = [(p, action) for p, action in self.responses.items() if isinstance(action, Chi)]
        if chi:
            self._confirm_pending_riichi()
            if self.finished:
                return
            self._apply_chi(chi[0][0], chi[0][1])
            return
        self._confirm_pending_riichi()
        if self.finished:
            return
        if self._suufon():
            self._abort("四风连打")
            return
        self._next_turn()

    def _maybe_resolve_chankan(self) -> None:
        if self.finished or len(self.responses) < 3 or self.pending_kan is None:
            return
        self._note_passes()
        rons = [p for p, action in self.responses.items() if isinstance(action, Ron)]
        kind, payload, actor = self.pending_kan[0], self.pending_kan[1], self.pending_kan[2]
        if rons:
            if kind == "kakan":
                self.players[actor].hand.append(payload)
            self.pending_kan = None
            dummy = payload if kind == "kakan" else Tile(payload, False, -1)
            self._settle_rons(rons, actor, dummy, chankan=True, ankan=(kind == "ankan"))
            return
        if kind == "ankan":
            self._lock_ankan(actor, payload)
            self.calls_happened = True
            self._reveal_dora()
            self._add_set(actor, payload, None, False)
            self._draw_rinshan(actor)
            return
        self._lock_kakan(actor, payload)
        self.calls_happened = True
        self.pending_kandora = True
        self._draw_rinshan(actor)

    def _apply_pon_or_kan(self, player: int, action) -> None:
        if self._mark_river_called() is None:
            return
        self._break_ippatsu()
        self.calls_happened = True
        who = self.players[player]
        called = self.pending_tile
        if isinstance(action, Pon):
            tiles = [self._take(who, uid) for uid in action.uids]
            self.mjai.append({
                "type": "pon",
                "actor": player,
                "target": self.current,
                "pai": called.mjai(),
                "consumed": [tile.mjai() for tile in tiles],
            })
            who.melds.append(Meld("pon", tiles + [called], self.current))
            who.discard_forbid = {called.kind}
            self._add_set(player, called.kind, self.current, False)
            self.current = player
            self.phase = "turn"
            self.can_tsumo = False
            self.last_draw = None
            return
        if self._kan_aborts(player):
            self._abort("四杠散了")
            return
        tiles = [self._take(who, uid) for uid in action.uids]
        self.mjai.append({
            "type": "daiminkan",
            "actor": player,
            "target": self.current,
            "pai": called.mjai(),
            "consumed": [tile.mjai() for tile in tiles],
        })
        who.melds.append(Meld("daiminkan", tiles + [called], self.current))
        self.pending_kandora = True
        self._add_set(player, called.kind, self.current, True)
        self._draw_rinshan(player)

    def _apply_chi(self, player: int, action: Chi) -> None:
        if self._mark_river_called() is None:
            return
        self._break_ippatsu()
        self.calls_happened = True
        who = self.players[player]
        tiles = [self._take(who, uid) for uid in action.uids]
        self.mjai.append({
            "type": "chi",
            "actor": player,
            "target": self.current,
            "pai": self.pending_tile.mjai(),
            "consumed": [tile.mjai() for tile in tiles],
        })
        who.melds.append(Meld("chi", tiles + [self.pending_tile], self.current))
        who.discard_forbid = _chi_forbid(self.pending_tile.kind, tiles[0].kind, tiles[1].kind)
        self.current = player
        self.phase = "turn"
        self.can_tsumo = False
        self.last_draw = None

    def _draw_rinshan(self, player: int) -> None:
        if not any(tile is not None for tile in self.dead[:4]):
            self._abort("四杠散了")
            return
        index = next(i for i in range(4) if self.dead[i] is not None)
        tile = self.dead[index]
        self.dead[index] = None
        self.players[player].hand.append(tile)
        self.players[player].temp_furiten = False
        self.last_draw = tile
        self.mjai.append({"type": "tsumo", "actor": player, "pai": tile.mjai()})
        self.current = player
        self.phase = "turn"
        self.can_tsumo = True
        self.rinshan = True
        self.haitei_draw = False

    def _lock_ankan(self, player: int, kind: int) -> None:
        who = self.players[player]
        tiles = [tile for tile in who.hand if tile.kind == kind]
        who.hand = [tile for tile in who.hand if tile.kind != kind]
        who.melds.append(Meld("ankan", tiles, None))
        self.mjai.append({"type": "ankan", "actor": player, "consumed": [tile.mjai() for tile in tiles]})

    def _lock_kakan(self, player: int, tile: Tile) -> None:
        who = self.players[player]
        for meld in who.melds:
            if meld.kind == "pon" and meld.tiles[0].kind == tile.kind:
                self.mjai.append({
                    "type": "kakan",
                    "actor": player,
                    "pai": tile.mjai(),
                    "consumed": [item.mjai() for item in meld.tiles],
                })
                meld.kind = "kakan"
                meld.tiles.append(tile)
                return

    def _win_tsumo(self, player: int) -> None:
        score = self._score_tsumo(player)
        if score is None:
            raise ValueError("这手牌不能自摸")
        received = self._pay_tsumo(player, score)
        self._give_sticks(player)
        self.mjai.append({"type": "hora", "actor": player, "target": player})
        self.result = HandResult("win", "自摸", [WinRecord(player, None, score, received)], self._tenpai_all(), [False] * 4)
        self.finished = True
        self.phase = "end"

    def _settle_rons(self, winners: list[int], discarder: int, tile: Tile, chankan: bool, ankan: bool) -> None:
        ordered = [p for p in self._after(discarder) if p in winners]
        for winner in ordered:
            self.mjai.append({"type": "hora", "actor": winner, "target": discarder})
        records = []
        for index, winner in enumerate(ordered):
            score = self._score_ron(winner, tile, chankan=chankan, ankan=ankan)
            received = self._pay_ron(winner, discarder, score, honba=index == 0, sticks=index == 0)
            records.append(WinRecord(winner, discarder, score, received))
        if not chankan and not ankan:
            self._mark_river_called()
        self.result = HandResult("win", "荣和", records, self._tenpai_all(), [False] * 4)
        self.finished = True
        self.phase = "end"

    def _pay_tsumo(self, winner: int, score: HandScore) -> int:
        dealer_win = winner == self.dealer
        pao_mult, feeder = self._pao_mult(winner, score)
        normal_mult = score.yakuman - pao_mult
        deltas = [0, 0, 0, 0]
        others = [p for p in range(4) if p != winner]
        if score.yakuman == 0:
            dealer_pay, other_pay = tsumo_points(score.han, score.fu, 0, dealer_win)
            for player in others:
                pay = dealer_pay if player == self.dealer else other_pay
                pay += 100 * self.honba
                deltas[player] -= pay
                deltas[winner] += pay
        else:
            if normal_mult:
                dealer_pay, other_pay = tsumo_points(0, 0, normal_mult, dealer_win)
                for player in others:
                    pay = dealer_pay if player == self.dealer else other_pay
                    deltas[player] -= pay
                    deltas[winner] += pay
            if pao_mult:
                dealer_pay, other_pay = tsumo_points(0, 0, pao_mult, dealer_win)
                total = sum(dealer_pay if player == self.dealer else other_pay for player in others)
                total += 100 * self.honba * len(others)
                deltas[feeder] -= total
                deltas[winner] += total
            elif self.honba:
                for player in others:
                    deltas[player] -= 100 * self.honba
                    deltas[winner] += 100 * self.honba
        self._apply(deltas)
        return deltas[winner]

    def _pay_ron(self, winner: int, discarder: int, score: HandScore, honba: bool, sticks: bool) -> int:
        dealer_win = winner == self.dealer
        pao_mult, feeder = self._pao_mult(winner, score)
        honba_points = 300 * self.honba if honba else 0
        if score.yakuman and pao_mult:
            normal_mult = score.yakuman - pao_mult
            normal = ron_points(0, 0, normal_mult, dealer_win) if normal_mult else 0
            pao_points = ron_points(0, 0, pao_mult, dealer_win)
            discarder_part, feeder_part = split_half(pao_points + honba_points)
            deltas = [0, 0, 0, 0]
            deltas[discarder] -= normal + discarder_part
            deltas[feeder] -= feeder_part
            deltas[winner] += normal + discarder_part + feeder_part
        else:
            base = ron_points(score.han, score.fu, score.yakuman, dealer_win)
            deltas = [0, 0, 0, 0]
            deltas[discarder] -= base + honba_points
            deltas[winner] += base + honba_points
        if sticks and self.sticks:
            deltas[winner] += 1000 * self.sticks
            self.sticks = 0
        self._apply(deltas)
        return deltas[winner]

    def _pao_mult(self, winner: int, score: HandScore) -> tuple[int, int | None]:
        pao = self.players[winner].pao
        if pao is None or (self.rinshan and self.pao_rinshan_exempt):
            return 0, None
        name, feeder = pao
        names = {item[0] for item in score.yaku}
        if name == "大三元" and name in names:
            return 1, feeder
        if name == "大四喜" and name in names:
            return 2, feeder
        return 0, None

    def _give_sticks(self, player: int) -> None:
        if self.sticks:
            self.scores[player] += 1000 * self.sticks
            self.sticks = 0

    def _apply(self, deltas: list[int]) -> None:
        for index, delta in enumerate(deltas):
            self.scores[index] += delta

    def _score_tsumo(self, player: int) -> HandScore | None:
        who = self.players[player]
        n_melds = 4 - len(who.melds)
        if not is_agari_shape(tuple(counts_of(who.hand)), n_melds):
            return None
        win = self.last_draw.kind if self.last_draw is not None else who.hand[-1].kind
        flexible = player == self.dealer and who.first_action and not self.calls_happened
        return self._score(player, who.hand, win, True, False, False, flexible)

    def _score_ron(self, player: int, tile: Tile, chankan: bool, ankan: bool) -> HandScore | None:
        who = self.players[player]
        if ankan:
            trial = who.hand + [Tile(tile.kind, False, -1)]
            if not is_kokushi(tuple(counts_of(trial))):
                return None
        else:
            trial = who.hand + [tile]
        n_melds = 4 - len(who.melds)
        if not is_agari_shape(tuple(counts_of(trial)), n_melds):
            return None
        return self._score(player, trial, tile.kind, False, chankan, ankan, False)

    def _score(self, player, tiles, win_kind, is_tsumo, chankan, ankan, flexible) -> HandScore | None:
        who = self.players[player]
        indicators, ura = self._dora_sources(is_tsumo)
        ctx = ScoreContext(
            win_kind=win_kind,
            is_tsumo=is_tsumo,
            seat_wind=EAST + (player - self.dealer) % 4,
            round_wind=EAST + self.kyoku // 4,
            riichi=who.riichi or who.double_riichi,
            double_riichi=who.double_riichi,
            ippatsu=who.ippatsu,
            rinshan=self.rinshan and is_tsumo,
            chankan=chankan and not ankan,
            haitei=self.haitei_draw and is_tsumo and not self.rinshan,
            houtei=self.houtei_discard and not is_tsumo,
            tenhou=is_tsumo and player == self.dealer and who.first_action and not self.calls_happened,
            chiihou=is_tsumo and player != self.dealer and who.first_action and not self.calls_happened,
            dora_indicators=tuple(indicators),
            ura_indicators=tuple(ura),
            aka=aka_count(tiles) + aka_count(tile for meld in who.melds for tile in meld.tiles),
            open_melds=tuple(meld.view() for meld in who.melds),
            flexible_win=flexible,
        )
        concealed = counts_of(tiles)
        all_kinds = [tile.kind for tile in tiles]
        for meld in who.melds:
            all_kinds.extend(tile.kind for tile in meld.tiles)
        return score_hand(concealed, all_kinds, ctx)

    def _dora_sources(self, is_tsumo: bool) -> tuple[list[int], list[int]]:
        revealed = self.n_dora
        if self.pending_kandora and self.rinshan and is_tsumo:
            revealed += 1
        indicators = []
        ura = []
        for index in range(revealed):
            indicator = self.dead[5 + 2 * index]
            under = self.dead[4 + 2 * index]
            if indicator is not None:
                indicators.append(indicator.kind)
            if under is not None:
                ura.append(under.kind)
        return indicators, ura

    def _furiten(self, player: int) -> bool:
        who = self.players[player]
        if who.riichi_furiten or who.temp_furiten:
            return True
        ready = waits(who.hand, 4 - len(who.melds))
        return any(item.tile.kind in ready for item in who.river)

    def _confirm_pending_riichi(self) -> None:
        if self.pending_riichi is None:
            return
        player, double = self.pending_riichi
        self.pending_riichi = None
        who = self.players[player]
        self.scores[player] -= 1000
        self.sticks += 1
        self.mjai.append({"type": "reach_accepted", "actor": player})
        who.riichi = True
        who.double_riichi = double
        who.ippatsu = True
        if all(item.riichi for item in self.players):
            self._abort("四家立直")

    def _cancel_pending_riichi(self) -> None:
        self.pending_riichi = None

    def _next_turn(self) -> None:
        self._draw((self.current + 1) % 4)

    def _exhaustive(self) -> None:
        nagashi = [self._is_nagashi(p) for p in range(4)]
        tenpai = self._tenpai_all()
        if any(nagashi):
            self._pay_nagashi(nagashi)
        else:
            self._pay_noten(tenpai)
        self.mjai.append({"type": "ryukyoku"})
        self.result = HandResult("draw", "荒牌", [], tenpai, nagashi)
        self.finished = True
        self.phase = "end"

    def _reveal_dora(self) -> None:
        marker = self.dead[5 + 2 * self.n_dora]
        self.n_dora += 1
        if marker is not None:
            self.mjai.append({"type": "dora", "dora_marker": marker.mjai()})

    def _abort(self, reason: str) -> None:
        self.mjai.append({"type": "ryukyoku"})
        self.result = HandResult("abort", reason, [], [False] * 4, [False] * 4)
        self.finished = True
        self.phase = "end"

    def _is_nagashi(self, player: int) -> bool:
        river = self.players[player].river
        if not river:
            return False
        return all(is_terminal_or_honor(item.tile.kind) and not item.called for item in river)

    def _pay_nagashi(self, nagashi: list[bool]) -> None:
        for winner, flag in enumerate(nagashi):
            if not flag:
                continue
            dealer_win = winner == self.dealer
            dealer_pay, other_pay = tsumo_points(5, 30, 0, dealer_win)
            for player in range(4):
                if player == winner:
                    continue
                pay = dealer_pay if player == self.dealer else other_pay
                pay += 100 * self.honba
                self.scores[player] -= pay
                self.scores[winner] += pay

    def _pay_noten(self, tenpai: list[bool]) -> None:
        ready = [i for i, flag in enumerate(tenpai) if flag]
        waiting = [i for i, flag in enumerate(tenpai) if not flag]
        if len(ready) in (0, 4):
            return
        total = 3000
        each_pay = total // len(waiting)
        each_get = total // len(ready)
        for player in waiting:
            self.scores[player] -= each_pay
        for player in ready:
            self.scores[player] += each_get

    def _tenpai_all(self) -> list[bool]:
        flags = []
        for who in self.players:
            flags.append(bool(waits(who.hand, 4 - len(who.melds))))
        return flags

    def _suufon(self) -> bool:
        if self.calls_happened:
            return False
        rivers = [who.river for who in self.players]
        if any(len(river) != 1 for river in rivers):
            return False
        kinds = [river[0].tile.kind for river in rivers]
        return len(set(kinds)) == 1 and kinds[0] in WINDS

    def _kan_aborts(self, player: int) -> bool:
        owners = []
        for index, who in enumerate(self.players):
            for meld in who.melds:
                if meld.kind in KAN_KINDS:
                    owners.append(index)
        return len(owners) >= 3 and any(owner != player for owner in owners)

    def _add_set(self, player: int, kind: int, feeder: int | None, from_daiminkan: bool) -> None:
        who = self.players[player]
        if kind not in who.sets:
            who.sets.add(kind)
        if feeder is None:
            return
        if kind in DRAGONS and who.pao is None:
            if sum(1 for item in who.sets if item in DRAGONS) == 3:
                who.pao = ("大三元", feeder)
                self.pao_rinshan_exempt = from_daiminkan
        if kind in WINDS and who.pao is None:
            if sum(1 for item in who.sets if item in WINDS) == 4:
                who.pao = ("大四喜", feeder)
                self.pao_rinshan_exempt = from_daiminkan

    def _break_ippatsu(self) -> None:
        for who in self.players:
            who.ippatsu = False

    def _mark_river_called(self) -> River | None:
        river = self.players[self.current].river
        if not river:
            return None
        river[-1].called = True
        return river[-1]

    def _take(self, who: Player, uid: int) -> Tile:
        for index, tile in enumerate(who.hand):
            if tile.uid == uid:
                return who.hand.pop(index)
        raise ValueError(f"手里没有这张牌 {uid}")

    def _after(self, player: int) -> list[int]:
        return [(player + 1 + offset) % 4 for offset in range(3)]

    def _distance(self, source: int, target: int) -> int:
        return (target - source) % 4

    def _pon_choices(self, who: Player, kind: int) -> list[tuple[int, int]]:
        tiles = [tile for tile in who.hand if tile.kind == kind]
        found = []
        for i in range(len(tiles)):
            for j in range(i + 1, len(tiles)):
                found.append((tiles[i].uid, tiles[j].uid))
        return found

    def _kan_choices(self, who: Player, kind: int) -> list[tuple[int, int, int]]:
        tiles = [tile for tile in who.hand if tile.kind == kind]
        found = []
        for i in range(len(tiles)):
            for j in range(i + 1, len(tiles)):
                for k in range(j + 1, len(tiles)):
                    found.append((tiles[i].uid, tiles[j].uid, tiles[k].uid))
        return found

    def _chi_choices(self, who: Player, tile: Tile) -> list[tuple[tuple[int, int], set[int]]]:
        if tile.kind >= 27:
            return []
        found = []
        by_kind: dict[int, list[Tile]] = {}
        for item in who.hand:
            by_kind.setdefault(item.kind, []).append(item)
        rank = tile.kind % 9
        suit = tile.kind // 9
        patterns = []
        if rank >= 2:
            patterns.append((tile.kind - 2, tile.kind - 1))
        if 1 <= rank <= 7:
            patterns.append((tile.kind - 1, tile.kind + 1))
        if rank <= 6:
            patterns.append((tile.kind + 1, tile.kind + 2))
        for a, b in patterns:
            if a // 9 != suit or b // 9 != suit or a not in by_kind or b not in by_kind:
                continue
            for left in by_kind[a]:
                for right in by_kind[b]:
                    if left.uid == right.uid:
                        continue
                    forbid = _chi_forbid(tile.kind, a, b)
                    found.append(((left.uid, right.uid), forbid))
        return found

    def _unique_calls(self, choices, width: int) -> list[tuple]:
        seen = set()
        unique = []
        hand = {tile.uid: tile for who in self.players for tile in who.hand}
        for choice in choices:
            key = tuple(sorted((hand[uid].kind, hand[uid].aka) for uid in choice))
            if key in seen:
                continue
            seen.add(key)
            unique.append(choice)
        return unique

    def _call_has_discard(self, who: Player, uids, forbid: set[int]) -> bool:
        left = [tile.kind for tile in who.hand if tile.uid not in uids]
        return any(kind not in forbid for kind in left)

    def _note_passes(self) -> None:
        for player, chosen in self.responses.items():
            if not isinstance(chosen, Pass):
                continue
            actions = self._chankan_actions(player) if self.phase == "chankan" else self._call_actions(player)
            if any(isinstance(action, Ron) for action in actions):
                self.players[player].temp_furiten = True
                if self.players[player].riichi:
                    self.players[player].riichi_furiten = True


def _chi_forbid(called: int, a: int, b: int) -> set[int]:
    low, mid, high = sorted((called, a, b))
    forbid = {called}
    if called == low and high % 9 != 8 and (high + 1) // 9 == high // 9:
        forbid.add(high + 1)
    if called == high and low % 9 != 0 and (low - 1) // 9 == low // 9:
        forbid.add(low - 1)
    return forbid
