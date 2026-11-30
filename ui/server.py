"""本地牌桌。自家手动出牌，另外三家用两层网络。"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulator.agent import (  # noqa: E402
    Ankan,
    JudgmentNet,
    Chi,
    Daiminkan,
    Discard,
    Kakan,
    Kyuushu,
    Pass,
    Pon,
    Ron,
    TurnView,
    Tsumo,
    _answer,
    _kan_action,
)
from simulator.game import Game  # noqa: E402
from simulator.match import Match  # noqa: E402

HERE = Path(__file__).resolve().parent
HUMAN = 0
LOCK = threading.Lock()
WINDS = "东南西北"
AI = JudgmentNet()


class Table:
    def __init__(self) -> None:
        self.match = Match()
        self.game = Game(
            self.match.scores,
            self.match.sticks,
            self.match.kyoku,
            self.match.honba,
            self.match.dealer,
            self.match.rng,
        )
        self.advanced = False
        self._run_others()

    def restart(self) -> None:
        self.match = Match()
        self._open()

    def next_hand(self) -> None:
        self._settle()
        if self.match.finished:
            self.restart()
            return
        self._open()

    def _open(self) -> None:
        self.game = Game(
            self.match.scores,
            self.match.sticks,
            self.match.kyoku,
            self.match.honba,
            self.match.dealer,
            self.match.rng,
        )
        self.advanced = False
        self._run_others()

    def _settle(self) -> None:
        if self.advanced or not self.game.finished or self.game.result is None:
            return
        self.match.sticks = self.game.sticks
        self.match.hands.append(self.game.result)
        self.match._advance(self.game)
        self.advanced = True

    def act(self, index: int) -> None:
        if self.game.finished or HUMAN not in self.game.actors():
            raise ValueError("现在不是你的回合")
        actions = self.game.legal_actions(HUMAN)
        if index < 0 or index >= len(actions):
            raise ValueError("没有这个动作")
        self.game.act(HUMAN, actions[index])
        self._run_others()

    def _run_others(self) -> None:
        for _ in range(80):
            if self.game.finished or HUMAN in self.game.actors():
                break
            actors = self.game.actors()
            if not actors:
                break
            player = actors[0]
            actions = self.game.legal_actions(player)
            if not actions:
                break
            self.game.act(player, _ai_action(self.game, player, actions))
        self._settle()


def _ai_action(game: Game, player: int, actions: list):
    if game.phase != "turn":
        return _answer(game, player, actions)
    if any(isinstance(action, Tsumo) for action in actions):
        return next(action for action in actions if isinstance(action, Tsumo))
    if any(isinstance(action, Kyuushu) for action in actions):
        return next(action for action in actions if isinstance(action, Kyuushu))
    kan = _kan_action(game, player, actions)
    if kan is not None:
        return kan
    discards = [action for action in actions if isinstance(action, Discard)]
    return AI.choose(TurnView(game, player, discards))


def _face(kind: int, aka: bool = False) -> str:
    if kind >= 27:
        return "东南西北白发中"[kind - 27]
    text = "一二三四五六七八九"[kind % 9] + "万筒索"[kind // 9]
    return "赤" + text if aka else text


def _tile(tile) -> dict:
    return {"kind": tile.kind, "aka": tile.aka, "uid": tile.uid, "name": _face(tile.kind, tile.aka)}


def _action(index: int, action, game: Game) -> dict:
    if isinstance(action, Discard):
        return {"index": index, "op": "discard", "uid": action.uid, "riichi": action.riichi}
    if isinstance(action, (Pon, Chi, Daiminkan)):
        names = []
        hand = game.players[HUMAN].hand
        for uid in action.uids:
            tile = next(item for item in hand if item.uid == uid)
            names.append(_face(tile.kind, tile.aka))
        label = {"Pon": "碰", "Chi": "吃", "Daiminkan": "大明杠"}[type(action).__name__]
        return {"index": index, "op": type(action).__name__.lower(), "label": label + " " + " ".join(names), "uids": list(action.uids)}
    if isinstance(action, Ankan):
        return {"index": index, "op": "ankan", "label": f"暗杠 {_face(action.kind)}"}
    if isinstance(action, Kakan):
        return {"index": index, "op": "kakan", "label": "加杠", "uid": action.uid}
    labels = {Tsumo: "自摸", Ron: "荣和", Kyuushu: "九种九牌", Pass: "跳过"}
    return {"index": index, "op": type(action).__name__.lower(), "label": labels[type(action)]}


def _state(table: Table) -> dict:
    game = table.game
    seats = []
    for seat, who in enumerate(game.players):
        open_hand = seat == HUMAN
        seats.append(
            {
                "seat": seat,
                "score": game.scores[seat],
                "dealer": seat == game.dealer,
                "riichi": who.riichi,
                "furiten": who.riichi_furiten or who.temp_furiten,
                "hand": [_tile(tile) for tile in who.hand] if open_hand else [],
                "hand_count": len(who.hand),
                "river": [
                    {**_tile(item.tile), "riichi": item.riichi, "called": item.called} for item in who.river
                ],
                "melds": [
                    {"kind": meld.kind, "tiles": [_tile(tile) for tile in meld.tiles]} for meld in who.melds
                ],
            }
        )
    indicators = []
    for index in range(game.n_dora):
        tile = game.dead[5 + 2 * index]
        if tile is not None:
            indicators.append(_tile(tile))
    legal = []
    yours = not game.finished and HUMAN in game.actors()
    if yours:
        for index, action in enumerate(game.legal_actions(HUMAN)):
            legal.append(_action(index, action, game))
    result = None
    if game.result is not None:
        result = {
            "kind": game.result.kind,
            "reason": game.result.reason,
            "wins": [
                {
                    "winner": win.winner,
                    "loser": win.loser,
                    "received": win.received,
                    "han": win.score.han,
                    "fu": win.score.fu,
                    "yaku": [f"{name} {han}" for name, han in win.score.yaku],
                }
                for win in game.result.wins
            ],
            "tenpai": game.result.tenpai,
        }
    wind = WINDS[game.kyoku // 4 % 4]
    return {
        "you": HUMAN,
        "kyoku": f"{wind}{game.kyoku % 4 + 1}局",
        "honba": game.honba,
        "sticks": game.sticks,
        "wall": len(game.live),
        "phase": game.phase,
        "current": game.current,
        "finished": game.finished or table.match.finished,
        "match_over": table.match.finished,
        "end_reason": table.match.end_reason,
        "dora": indicators,
        "pending": _tile(game.pending_tile) if game.pending_tile is not None else None,
        "last_draw": game.last_draw.uid if game.last_draw is not None and game.current == HUMAN else None,
        "seats": seats,
        "legal": legal,
        "yours": yours,
        "result": result,
    }


TABLE = Table()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, body: bytes, content: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/state":
            with LOCK:
                payload = json.dumps(_state(TABLE), ensure_ascii=False).encode("utf-8")
            self._send(200, payload, "application/json; charset=utf-8")
            return
        rel = "index.html" if path == "/" else path.lstrip("/")
        file = (HERE / rel).resolve()
        if not str(file).startswith(str(HERE)) or not file.is_file():
            self._send(404, b"not found", "text/plain")
            return
        kind = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}.get(file.suffix, "application/octet-stream")
        self._send(200, file.read_bytes(), kind)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            data = {}
        try:
            with LOCK:
                if path == "/api/new":
                    TABLE.restart()
                elif path == "/api/next":
                    TABLE.next_hand()
                elif path == "/api/act":
                    TABLE.act(int(data["index"]))
                else:
                    self._send(404, b"not found", "text/plain")
                    return
                payload = json.dumps(_state(TABLE), ensure_ascii=False).encode("utf-8")
            self._send(200, payload, "application/json; charset=utf-8")
        except (KeyError, TypeError, ValueError) as exc:
            self._send(400, json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("http://127.0.0.1:8765", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
