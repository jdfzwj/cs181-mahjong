"""RiichiEnv 适配契约，覆盖真实决策窗口、计分、信息隔离和跨局行为。"""

import json
import random
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from riichienv import Action, ActionType as A, Conditions, HandEvaluator, parse_hand
from riichienv.convert import tid_to_mjai

from simulator.agent import Greedy, RandomPolicy, choose_action, play_hand
from simulator.game import Discard
from simulator.match import Match
from simulator.teacher import MortalTeacher
from simulator.tiles import RED
from ui.server import Table, _state


def fixed_match(hands, draw, **kwargs):
    """使用引擎 reset 的发牌序列构造回归局面。未指定的手牌由剩余牌补齐。"""
    pool = list(range(136))
    random.Random(42).shuffle(pool)

    def take(name):
        tile = next(t for t in pool if tid_to_mjai(t) == name)
        pool.remove(tile)
        return tile

    seats = [[take(name) for name in spec.split()] for spec in hands]
    first = take(draw)
    for i in range(len(seats), 4):
        seats.append([pool.pop() for _ in range(13)])
    wall = [t for i in (0, 4, 8) for seat in seats for t in seat[i:i + 4]]
    wall.extend(seat[12] for seat in seats)
    return Match("single", wall=wall + [first] + pool, **kwargs)


def native(position, kind):
    return next(a for a in position.actions if isinstance(a, Action) and a.action_type == kind)


def pass_all(match):
    match.step({seat: native(g, A.PASS) for seat, g in match.positions.items()})


DEALER = "1m 1m 1m 9m 9m 9m S S S W W W N"
WAIT_TWO = "3m 4m 4m 5m 6m 6m 7m 8m 2p 3p 4p 5s 5s"
READY = "9m 9m E E S S W W N N P P F"


class EngineTests(unittest.TestCase):
    def test_scores_for_pinfu_and_tanyao(self):
        hand, melds = parse_hand("234345m456p22678s")
        evaluator = HandEvaluator(hand, melds)
        tsumo = evaluator.calc(hand[-1], [], Conditions(tsumo=True, player_wind=1))
        self.assertEqual((tsumo.han, tsumo.fu, tsumo.tsumo_agari_oya, tsumo.tsumo_agari_ko), (3, 20, 1300, 700))
        ron = evaluator.calc(hand[-1], [], Conditions(riichi=True, ippatsu=True, player_wind=1))
        self.assertEqual((ron.han, ron.fu, ron.ron_agari), (4, 30, 7700))

    def test_dora_is_not_a_yaku(self):
        hand, melds = parse_hand("123456m234678p55s")
        self.assertFalse(HandEvaluator(hand, melds).calc(hand[-1], [17], Conditions()).is_win)

    def test_seven_pairs_and_kokushi(self):
        for spec, expected in (("112233m4455p6677s", 25), ("19m19p19s11234567z", 0)):
            hand, melds = parse_hand(spec)
            result = HandEvaluator(hand, melds).calc(hand[-1], [], Conditions(player_wind=1))
            self.assertTrue(result.is_win)
            self.assertEqual(result.fu, expected)

    def test_private_view_and_red_fives(self):
        match = Match(seed=42)
        game = match.positions[0]
        self.assertEqual(game.live_count, 69)
        self.assertEqual(len(game.players[0].hand), 14)
        self.assertTrue(all(not p.hand for p in game.players[1:]))
        self.assertFalse(hasattr(game, "env"))
        self.assertFalse(hasattr(game, "wall"))
        self.assertEqual(sum(game.visible_counts()), 15)
        self.assertEqual([tid_to_mjai(t) for t in RED], ["5mr", "5pr", "5sr"])
        with self.assertRaises(ValueError):
            match.step({0: Discard(500)})
        self.assertEqual(match.live_count, 69)

    def test_riichi_discard_is_the_selected_tile(self):
        match = fixed_match([READY], "2m")
        game = match.positions[0]
        uid = next(t.uid for t in game.players[0].hand if t.name() == "E")
        self.assertNotIn(Discard(uid, True), game.discards)
        match.step({0: Discard(game.draw, True)})
        self.assertEqual(match.declaration.events[0]["type"], "reach")
        if any(not g.discards for g in match.positions.values()):
            pass_all(match)
        self.assertEqual(match.env.discards[0], [game.draw])
        self.assertEqual(match.env.riichi_declared[0], True)
        self.assertEqual((match.scores[0], match.sticks), (24000, 1))

    def test_ron_on_declaration(self):
        match = fixed_match([READY, WAIT_TWO], "2m")
        match.step({0: Discard(match.positions[0].draw, True)})
        actions = {p: native(g, A.RON if p == 1 else A.PASS) for p, g in match.positions.items()}
        result = match.step(actions)
        self.assertTrue(match.finished)
        self.assertEqual(match.sticks, 0)
        self.assertEqual(result.events[0]["actor"], 1)
        self.assertEqual(sum(match.scores), 100000)

    def test_simultaneous_ron(self):
        west = "2m 3p 3p 4p 4p 5p 5p 6p 6p 7p 7p 9p 9p"
        north = "1s 1s 4s 4s 6s 6s 7s 7s 8s 8s 9s 9s E"
        match = fixed_match([DEALER, WAIT_TWO, west, north], "2m",
                            scores=[25000, 25000, 25000, 23000], sticks=2, honba=1)
        match.step({0: Discard(match.positions[0].draw)})
        self.assertEqual(set(match.positions), {1, 2})
        replies = {p: native(g, A.RON) for p, g in match.positions.items()}
        with self.assertRaises(ValueError):
            match.step({1: replies[1]})
        result = match.step(replies)
        self.assertEqual({e["actor"] for e in result.events}, {1, 2})
        self.assertEqual(match.sticks, 0)
        self.assertEqual(sum(match.scores), 100000)

    def test_temporary_furiten(self):
        south = "2m 1s 1s 2s 2s 3s 3s 4s 4s 6s 6s 8s 9s"
        north = "9p 9p 9p E E P P F F C C 5p 5p"
        match = fixed_match([DEALER, south, WAIT_TWO, north], "2m")
        match.step({0: Discard(match.positions[0].draw)})
        native(match.positions[2], A.RON)
        pass_all(match)
        self.assertTrue(match.env.missed_agari_doujun[2])
        two = next(a for a in match.positions[1].discards if a.uid // 4 == 1)
        match.step({1: two})
        self.assertNotIn(A.RON, [a.action_type for a in match.positions[2].actions])
        pass_all(match)
        # RiichiEnv 在下一次打牌时清除同巡振听。
        self.assertIsNotNone(match.positions[2].draw)
        match.step({2: Discard(match.positions[2].draw)})
        self.assertFalse(match.env.missed_agari_doujun[2])

    def test_chi_kuikae_and_visible_count(self):
        south = "5m 6m 4m 7m 2m 9m 9m 9p 9p 9s 9s E E"
        match = fixed_match(["1p 1p 1p 2p 2p 2p 3p 3p 3p 4p 4p 4p 5p", south], "4m")
        match.step({0: Discard(match.positions[0].draw)})
        before = match.positions[1].visible_counts()
        match.step({p: native(g, A.CHI if p == 1 else A.PASS) for p, g in match.positions.items()})
        game = match.positions[1]
        self.assertEqual(game.visible_counts(), before)
        self.assertTrue(game.players[0].river[-1].called)
        self.assertTrue({3, 6}.isdisjoint(a.uid // 4 for a in game.discards))

    def test_seeded_full_match(self):
        match = Match(seed=42)
        match.play([Greedy()] * 4)
        self.assertTrue(match.finished)
        self.assertTrue(any(h.kyoku >= 4 for h in match.hands))
        self.assertTrue(any(h.honba for h in match.hands))
        self.assertTrue(all(h.events for h in match.hands))
        self.assertEqual(sum(match.scores), 100000)
        self.assertEqual(sorted(match.env.ranks()), [1, 2, 3, 4])
        self.assertAlmostEqual(sum(match.table_points()), 0)
        self.assertFalse(match.positions)

    def test_seeded_east_game_and_single(self):
        for mode in ("tonpuu", "single"):
            games = []
            for _ in range(2):
                match = Match(mode, seed=23)
                match.play([RandomPolicy(88)] * 4)
                self.assertEqual(sum(match.scores) + match.sticks * 1000, 100000)
                games.append(match.hands)
            self.assertEqual(*games)
            self.assertEqual(len(games[0]) == 1, mode == "single")


class ConsumerTests(unittest.TestCase):
    def test_table_pauses_on_result(self):
        table = Table(seed=42)
        with self.assertRaises(ValueError):
            table.next_hand()
        with self.assertRaises(ValueError):
            table.act(-1)
        for _ in range(140):
            state = _state(table)
            json.dumps(state)
            self.assertFalse(any(p["hand"] for p in state["seats"][1:]))
            if state["finished"]:
                break
            choice = choose_action(table.game, Greedy())
            table.act(table.game.actions.index(choice))
        self.assertTrue(state["finished"])
        self.assertEqual(state["kyoku"], "东1局")
        self.assertFalse(state["legal"])
        self.assertTrue(state["result"]["wins"][0]["yaku"])
        self.assertEqual(len(table.match.hands), 1)
        table.next_hand()
        self.assertEqual(_state(table)["kyoku"], "东2局")
        self.assertEqual(len(table.match.hands), 1)

    def test_mortal_reach_and_discard_stream(self):
        class Session:
            def __init__(self, engine, seat):
                self.seat = seat

            def react(self, event):
                if event["type"] == "tsumo":
                    return {"type": "reach", "actor": self.seat}
                if event["type"] == "reach":
                    return {"type": "dahai", "actor": self.seat, "pai": "2m", "tsumogiri": True}

        module = SimpleNamespace(Session=Session, load_engine=lambda device: object())
        teacher = MortalTeacher()
        match = fixed_match([READY], "2m")
        with patch.dict(sys.modules, inference=module):
            teacher.open()
            action = teacher.choose(match.observations[0], match.positions[0].actions)
            self.assertEqual(action, Discard(match.positions[0].draw, True))
            match.step({0: action})
            teacher.observe(match.declaration)
            teacher.observe(match.env.get_observation(0))
        self.assertEqual([e["type"] for e in teacher.history[0]][-2:], ["reach", "dahai"])

    def test_mortal_mjai_stream(self):
        class Session:
            def __init__(self, engine, seat):
                self.seat = seat

            def react(self, event):
                if event["type"] == "tsumo" and event["actor"] == self.seat:
                    return {"type": "dahai", "actor": self.seat, "pai": event["pai"], "tsumogiri": True}
                return None

        module = SimpleNamespace(Session=Session, load_engine=lambda device: object())
        teacher = MortalTeacher()
        with patch.dict(sys.modules, inference=module):
            match = Match("single", seed=42)
            play_hand(match, [Greedy()] * 4, teacher=teacher)
        self.assertTrue(match.finished)
        for seat, history in enumerate(teacher.history):
            self.assertEqual(history[0]["type"], "start_game")
            for other, tiles in enumerate(history[1]["tehais"]):
                if seat != other:
                    self.assertEqual(tiles, ["?"] * 13)
            for event in history:
                if event["type"] == "tsumo" and event["actor"] != seat:
                    self.assertEqual(event["pai"], "?")


if __name__ == "__main__":
    unittest.main()
