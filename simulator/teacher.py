"""成熟模型当老师。

学生不读这个网络的权重。每一手把局面按 mjai 交给模型，模型打哪张、鸣不鸣，对局就照做。
学生只把自己的出牌特征往模型选出的那张上推。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .game import Ankan, Chi, Daiminkan, Discard, Game, Kakan, Pass, Pon, Ron, Tsumo
from .tiles import AKA_KINDS


ROOT = Path(__file__).resolve().parents[1] / "teacher" / "Mortal-S42"


class MortalClosed(RuntimeError):
    """杠之后岭上多摸的牌，老师的牌山计数先到头。这一局余下的决策不再问它。"""


class MortalTeacher:
    def __init__(self, root: Path | None = None, device: str = "cpu") -> None:
        self.root = root or ROOT
        self.device = device
        self._engine = None
        self.sessions = []
        self.sent: list[list[dict]] = []
        self.cursor = 0
        self.pending: dict[int, dict | None] = {}
        self.closed = False

    def open(self, game: Game) -> None:
        root = str(self.root)
        if root not in sys.path:
            sys.path.insert(0, root)
        from inference import Session, load_engine

        engine = self._load(load_engine)
        self.sessions = []
        self.sent = []
        self.cursor = 0
        self.pending = {}
        self.closed = False
        for seat in range(4):
            session = Session(engine, seat)
            events = _opening(game, seat)
            reaction = None
            for event in events:
                reaction = session.react(event)
            self.sessions.append(session)
            self.sent.append(events)
            self.pending[seat] = reaction

    def sync(self, game: Game) -> None:
        while self.cursor < len(game.mjai):
            event = game.mjai[self.cursor]
            self.cursor += 1
            for seat in range(4):
                shown = _hide(event, seat)
                try:
                    reaction = self.sessions[seat].react(shown)
                except RuntimeError as err:
                    if "exhausted yama" not in str(err):
                        raise
                    self.closed = True
                    raise MortalClosed from err
                self.sent[seat].append(shown)
                self.pending[seat] = reaction

    def turn(self, game: Game, player: int, actions: list):
        reaction = self.pending.get(player)
        if reaction is None:
            raise RuntimeError(f"老师没有给座位 {player} 出牌")
        kind = reaction["type"]
        if kind == "hora":
            found = next((action for action in actions if isinstance(action, Tsumo)), None)
            if found is None:
                raise RuntimeError("老师要和牌，这一手在规则里不能和")
            return found
        if kind == "ankan":
            tile_kind = _parse_pai(reaction["consumed"][0])[0]
            found = next((action for action in actions if isinstance(action, Ankan) and action.kind == tile_kind), None)
            if found is None:
                raise RuntimeError("老师要暗杠，规则里没有这个杠")
            return found
        if kind == "kakan":
            tile_kind, aka = _parse_pai(reaction["pai"])
            found = _kakan(game, player, actions, tile_kind, aka)
            if found is None:
                raise RuntimeError("老师要加杠，规则里没有这个杠")
            return found
        if kind == "reach":
            pai = self._riichi_pai(player, reaction)
            return _match_discard(game, player, actions, pai, True)
        if kind == "dahai":
            return _match_discard(game, player, actions, reaction["pai"], False)
        raise RuntimeError(f"老师在自己回合给出了 {kind}")

    def call(self, game: Game, player: int, actions: list):
        reaction = self.pending.get(player)
        if reaction is None or reaction.get("type") in (None, "none"):
            return next(action for action in actions if isinstance(action, Pass))
        kind = reaction["type"]
        if kind == "hora":
            found = next((action for action in actions if isinstance(action, Ron)), None)
            if found is None:
                return next(action for action in actions if isinstance(action, Pass))
            return found
        if kind == "pon":
            found = _match_call(game, player, actions, Pon, reaction["consumed"])
            return found or next(action for action in actions if isinstance(action, Pass))
        if kind == "chi":
            found = _match_call(game, player, actions, Chi, reaction["consumed"])
            return found or next(action for action in actions if isinstance(action, Pass))
        if kind == "daiminkan":
            found = _match_call(game, player, actions, Daiminkan, reaction["consumed"])
            return found or next(action for action in actions if isinstance(action, Pass))
        return next(action for action in actions if isinstance(action, Pass))

    def _load(self, load_engine):
        if self._engine is None:
            self._engine = load_engine(self.device)
        return self._engine

    def _riichi_pai(self, player: int, reach: dict) -> str:
        from inference import Session

        peek = Session(self._engine, player)
        reaction = None
        for event in self.sent[player]:
            reaction = peek.react(event)
        if reaction is None or reaction.get("type") != "reach":
            raise RuntimeError("重放立直时老师没有宣言")
        follow = peek.react(json.dumps(reach))
        if follow is None or follow.get("type") != "dahai":
            raise RuntimeError("老师立直后没有给出宣言牌")
        return follow["pai"]


def _opening(game: Game, seat: int) -> list[dict]:
    if game.last_draw is None:
        raise RuntimeError("开局时没有摸牌")
    hands = []
    for player in range(4):
        tiles = [tile for tile in game.players[player].hand if tile.uid != game.last_draw.uid or player != game.current]
        if player == seat:
            row = [tile.mjai() for tile in tiles]
        else:
            row = ["?"] * len(tiles)
        if len(row) != 13:
            raise RuntimeError(f"座位 {player} 起手不是 13 张")
        hands.append(row)
    wind = "ESWN"[min(game.kyoku // 4, 3)]
    draw = game.last_draw.mjai() if seat == game.current else "?"
    return [
        {"type": "start_game", "names": ["0", "1", "2", "3"]},
        {
            "type": "start_kyoku",
            "bakaze": wind,
            "dora_marker": game.dead[5].mjai(),
            "kyoku": game.kyoku % 4 + 1,
            "honba": game.honba,
            "kyotaku": game.sticks,
            "oya": game.dealer,
            "scores": [int(score) for score in game.scores],
            "tehais": hands,
        },
        {"type": "tsumo", "actor": game.current, "pai": draw},
    ]


def _hide(event: dict, seat: int) -> dict:
    if event.get("type") == "tsumo" and event.get("actor") != seat:
        return {**event, "pai": "?"}
    return event


def _parse_pai(pai: str) -> tuple[int, bool]:
    if pai in "ESWNPFC":
        return "ESWNPFC".index(pai) + 27, False
    aka = pai.endswith("r")
    text = pai[:-1] if aka else pai
    rank = int(text[0])
    kind = "mps".index(text[1]) * 9 + rank - 1
    if aka and kind not in AKA_KINDS:
        raise RuntimeError(f"老师给出了不能是赤宝的牌 {pai}")
    return kind, aka


def _match_discard(game: Game, player: int, actions: list, pai: str, riichi: bool) -> Discard:
    kind, aka = _parse_pai(pai)
    hand = game.players[player].hand
    hits = []
    for action in actions:
        if not isinstance(action, Discard) or action.riichi != riichi:
            continue
        tile = next(tile for tile in hand if tile.uid == action.uid)
        if tile.kind == kind and tile.aka == aka:
            hits.append(action)
    if not hits:
        raise RuntimeError(f"老师要打 {pai}，立直={riichi}，合法出牌里没有")
    return hits[0]


def _kakan(game: Game, player: int, actions: list, kind: int, aka: bool) -> Kakan | None:
    hand = game.players[player].hand
    for action in actions:
        if not isinstance(action, Kakan):
            continue
        tile = next(tile for tile in hand if tile.uid == action.uid)
        if tile.kind == kind and tile.aka == aka:
            return action
    for action in actions:
        if isinstance(action, Kakan):
            tile = next(tile for tile in hand if tile.uid == action.uid)
            if tile.kind == kind:
                return action
    return None


def _match_call(game: Game, player: int, actions: list, cls, consumed: list[str]):
    need = sorted(_parse_pai(pai) for pai in consumed)
    hand = game.players[player].hand
    for action in actions:
        if not isinstance(action, cls):
            continue
        have = sorted(
            (next(tile for tile in hand if tile.uid == uid).kind,
             next(tile for tile in hand if tile.uid == uid).aka)
            for uid in action.uids
        )
        if have == need:
            return action
    return None
