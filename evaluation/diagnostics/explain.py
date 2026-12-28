"""从留出牌谱选取一个真实弃牌局面，生成可切换分差的单步决策演示。"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import islice
from pathlib import Path

from riichienv import Action

from decision.model import PlanningModel
from decision.planning import PlanningDiscard, SearchConfig
from decision.state import TurnView
from replay.houou import iter_games
from replay.tenhou import ActionDecision, ParseError, iter_hands, replay_actions_before_events
from simulator.rules.tiles import Tile
from simulator import Discard, Position

WINDS = "东南西北"


def presets(pos: Position) -> list[tuple[str, Position]]:
    names = ["牌谱原局面", "本家领先 1,000", "本家落后第一 5,000"]
    score_sum = sum(pos.scores)
    ordered = [pos.player, *sorted(
        (seat for seat in range(4) if seat != pos.player), key=lambda seat: (-pos.scores[seat], seat)
    )]
    situations = [(names[0], pos)]
    for name, head in zip(names[1:], [(34000, 33000, 20000), (28000, 33000, 24000)], strict=True):
        scores = pos.scores.copy()
        for seat, value in zip(ordered, (*head, score_sum - sum(head)), strict=True):
            scores[seat] = value
        situations.append((name, replace(pos, scores=scores)))
    return situations


def inspect(view: TurnView, points: PlanningDiscard, rank: PlanningDiscard) -> dict:
    game = view.game
    native = [action for action in game.actions if isinstance(action, Action)]
    estimates = rank.score_actions(game, native, game.discards, explain=True)
    best = max(estimates, key=lambda row: (row[0], row[1]))[2]
    a, b = points.plan(TurnView.from_position(game, collapse_equivalent=False), explain=True), rank.last_plan
    combined = {action: value for value, _, action in estimates}
    local = {row.action: row for row in a.actions}
    rows = []
    for row in b.actions:
        card = view.describe(row.action)
        rows.append({
            "id": f"{row.action.uid}-{int(row.action.riichi)}",
            "tile": card.tile.name(), "declare": row.action.riichi, "shanten": card.distance,
            "ukeire": card.ukeire, "ron_by_seat": row.by_seat, "any_ron": row.deal_in,
            "points": local[row.action].value - view.game.scores[view.player],
            "rank": 2.5 - row.value, "branches": row.branches,
            "echo_score": combined[row.action], "echo_best": row.action == best,
            "rank_best": row.action == b.actions[0].action, "points_best": row.action == a.actions[0].action,
        })
    winner = (Tile(best.uid).name() + (" · 立直" if best.riichi else "")
              if isinstance(best, Discard) else str(best.action_type).split(".")[-1])
    return {"scores": view.game.scores, "tenpai": b.p_tenpai, "choices": rows,
            "echo_action": winner, "echo_score": combined[best],
            "differs": a.actions[0].action != b.actions[0].action}


def choose_case(args, points, rank):
    logs = (log for log in iter_games(args.parquet) if log.split == "holdout")
    backup = None
    for number, log in enumerate(islice(logs, args.offset, args.offset + args.games), args.offset):
        def collect(_, position, choices, shown, event, index, active):
            if active and isinstance(shown, Discard):
                return ActionDecision(position, choices, shown, index)
            return None

        decisions = []
        for hand in iter_hands(log.events):
            try:
                decisions.extend(replay_actions_before_events(hand, collect, active_only=True))
            except ParseError:
                continue
        for item in sorted(decisions, key=lambda row: -row.position.kyoku):
            if len(item.position.discards) < 3:
                continue
            view = TurnView.from_position(item.position)
            if not view.post_riichi_choice or len(view.actions) < 3:
                continue
            # 用原局面的动作分歧挑选用于讲解的案例，不使用后续结果进行选择。
            scene = inspect(view, points, rank)
            choice = number, log, item, scene
            if backup is None:
                backup = choice
            if scene["differs"]:
                return choice
    if backup is None:
        raise ValueError("指定的留出牌谱中没有足够候选的立直后局面")
    return backup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--offset", type=int, default=0, help="测试分区的起始牌谱序号")
    args = parser.parse_args()
    if args.output.exists() or args.games < 1 or args.offset < 0 or args.output.suffix != ".html":
        parser.error("需要一个新的 HTML 路径、正数场数和非负偏移")
    model = PlanningModel.load(args.model)
    config = SearchConfig()
    points = PlanningDiscard(model, config, "points")
    rank = PlanningDiscard(model, config, "rank")
    number, record, item, actual = choose_case(args, points, rank)
    pos = item.position
    data = {
        "game": record.game_id, "game_index": number, "source": record.source,
        "round": f"{WINDS[min(3, pos.kyoku // 4)]}{pos.kyoku % 4 + 1}局",
        "honba": pos.honba, "sticks": pos.sticks, "live": pos.live_count, "hero": pos.player, "dealer": pos.dealer,
        "hand": [tile.name() for tile in sorted(pos.players[pos.player].hand, key=lambda tile: tile.uid)],
        "dora": [tile.name() for tile in pos.indicators],
        "players": [
            {"name": ("本家" if seat == pos.player else f"座位 {seat + 1}"), "dealer": seat == pos.dealer,
             "riichi": who.riichi, "river": [[row.tile.name(), row.riichi] for row in who.river],
             "melds": [[tile.name() for tile in group.tiles] for group in who.melds]}
            for seat, who in enumerate(pos.players)
        ],
        "shown": {"tile": Tile(item.shown.uid).name(), "declare": item.shown.riichi},
        "scenes": [
            {"name": name, **(actual if i == 0 else inspect(TurnView.from_position(game), points, rank))}
            for i, (name, game) in enumerate(presets(pos))
        ],
    }
    template = Path(__file__).with_name("templates").joinpath("decision.html").read_text(encoding="utf-8")
    embedded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("__SCENE_DATA__", embedded))
    print(f"{args.output} · {record.game_id} · 牌谱原局面两目标{'不同' if actual['differs'] else '相同'}")


if __name__ == "__main__":
    main()
