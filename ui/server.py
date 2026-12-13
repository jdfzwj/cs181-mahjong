"""本地半庄牌桌。人类坐 0 号位，默认对手为 Greedy。"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from riichienv import ActionType, MjaiReplay

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from simulator.agent import Greedy, choose_action
from simulator.game import Discard, Position, River
from simulator.match import Match
from simulator.tiles import Tile

HUMAN = 0
LOCK = threading.Lock()
WINDS = "东南西北"


class Table:
    def __init__(self, seed=None, ai=None):
        self.ai = ai or Greedy()
        self.restart(seed)

    def restart(self, seed=None):
        self.match = Match(seed=seed)
        self.result = None
        self._run_others()

    def next_hand(self):
        if self.result is None:
            raise ValueError("本局尚未结束")
        if self.match.finished:
            self.restart()
            return
        # 引擎已完成换局，此处只解除界面的结算暂停。
        self.result = None
        self._run_others()

    def act(self, index: int):
        if self.result is not None or HUMAN not in self.match.positions:
            raise ValueError("现在不是你的回合")
        actions = self.match.positions[HUMAN].actions
        if not 0 <= index < len(actions):
            raise ValueError("没有这个动作")
        self._run_others(actions[index])

    def _run_others(self, human=None):
        match = self.match
        while True:
            self.game = match.positions.get(HUMAN)
            if self.game is None:
                self.game = Position.from_observation(match.env.get_observation(HUMAN), match.live_count, [])
            self.furiten = match.env.missed_agari_doujun[HUMAN]
            self.current = match.env.current_player
            if HUMAN in match.positions and human is None:
                return
            choices = {
                seat: human if seat == HUMAN else choose_action(position, self.ai)
                for seat, position in match.positions.items()
            }
            result = match.step(choices)
            human = None
            if result is not None:
                self.game.scores = result.scores
                self.game.sticks = match.sticks
                self.game.pending_tile = None
                for seat, action in choices.items():
                    if isinstance(action, Discard):
                        who = self.game.players[seat]
                        who.river.append(River(Tile(action.uid), action.riichi))
                        who.hand = [t for t in who.hand if t.uid != action.uid]
                        self.game.draw = None
                self.result = _settlement(match, result)
                return


def _settlement(match, result):
    wins = [event for event in result.events if event["type"] == "hora"]
    if not wins:
        reason = next((e.get("reason") for e in result.events if e["type"] == "ryukyoku"), None)
        return {"kind": "draw", "reason": "荒牌流局" if reason == "exhaustive_draw" else reason, "wins": []}

    # 跨局后 win_results 已被清空。只回放刚结束的一局取得番符和役，点数直接取引擎结算。
    log = match.env.mjai_log
    end = max(i for i, event in enumerate(log) if event["type"] == "end_kyoku")
    start = max(i for i in range(end) if log[i]["type"] == "start_kyoku")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as stream:
        for event in [{"type": "start_game"}, *log[start:end + 1], {"type": "end_game"}]:
            print(json.dumps(event), file=stream)
        stream.flush()
        hand = next(MjaiReplay.from_jsonl(stream.name, "mjsoul").take_kyokus())
        scores = {ctx.seat: ctx.actual for ctx in hand.take_win_result_contexts()}
    rows = []
    for event in wins:
        seat = event["actor"]
        score = scores[seat]
        rows.append({
            "winner": seat, "loser": None if event.get("tsumo") else event["target"],
            "received": event["deltas"][seat], "han": score.han, "fu": score.fu,
            "yaku": [y.name for y in score.yaku_list()],
        })
    return {"kind": "win", "reason": "", "wins": rows}


def _tile(tile):
    return {"kind": tile.kind, "aka": tile.aka, "uid": tile.uid}


LABELS = {
    ActionType.CHI: "吃", ActionType.PON: "碰", ActionType.DAIMINKAN: "大明杠",
    ActionType.ANKAN: "暗杠", ActionType.KAKAN: "加杠", ActionType.RON: "荣和",
    ActionType.TSUMO: "自摸", ActionType.KYUSHU_KYUHAI: "九种九牌", ActionType.PASS: "跳过",
}


def _action(index, action):
    if isinstance(action, Discard):
        return {"index": index, "op": "discard", "uid": action.uid, "riichi": action.riichi}
    label = LABELS[action.action_type]
    for uid in action.consume_tiles:
        tile = Tile(uid)
        kind = tile.kind
        name = "东南西北白发中"[kind - 27] if kind >= 27 else "一二三四五六七八九"[kind % 9] + "万筒索"[kind // 9]
        label += " " + ("赤" if tile.aka else "") + name
    return {"index": index, "op": str(action.action_type).split(".")[-1].lower(), "label": label}


def _state(table: Table) -> dict:
    game = table.game
    seats = []
    for seat, who in enumerate(game.players):
        seats.append({
            "seat": seat, "score": game.scores[seat], "dealer": seat == game.dealer,
            "riichi": who.riichi, "furiten": seat == HUMAN and table.furiten,
            "hand": [_tile(t) for t in who.hand] if seat == HUMAN else [],
            "hand_count": len(who.hand) if seat == HUMAN else 13 - 3 * len(who.melds),
            "river": [{**_tile(r.tile), "riichi": r.riichi, "called": r.called} for r in who.river],
            "melds": [{"kind": m.kind, "tiles": [_tile(t) for t in m.tiles]} for m in who.melds],
        })
    yours = table.result is None
    return {
        "you": HUMAN, "kyoku": f"{WINDS[game.kyoku // 4]}{game.kyoku % 4 + 1}局",
        "honba": game.honba, "sticks": game.sticks, "wall": game.live_count,
        "phase": "turn" if game.discards else "response", "current": table.current,
        "finished": not yours, "match_over": table.match.finished,
        "end_reason": "半庄结束" if table.match.finished else "",
        "dora": [_tile(t) for t in game.indicators],
        "pending": _tile(game.pending_tile) if game.pending_tile else None,
        "last_draw": game.draw, "seats": seats,
        "legal": [_action(i, a) for i, a in enumerate(game.actions)] if yours else [],
        "yours": yours, "result": table.result,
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
