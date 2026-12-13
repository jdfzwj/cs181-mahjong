import unittest

import torch

from simulator.net import JudgmentNet, public_table
from simulator.game import Position, Player, River
from simulator.tiles import Tile
from simulator.tenhou import (
    POINT_UNIT,
    Decision,
    decode_meld,
    read_match,
    threat_target,
)


def _ids(kinds):
    used = [0] * 34
    out = []
    for kind in kinds:
        out.append(kind * 4 + 1 + used[kind])
        used[kind] += 1
    return out


def _table(hand, river=()):
    seats = [Player() for _ in range(4)]
    seats[2].river = [River(Tile(t)) for t in river]
    game = Position(0, seats, [25000] * 4, 0, 0, 0, 0, [Tile(108)], 69, [])
    return game, [[], list(hand), [], []]


class LogTests(unittest.TestCase):
    def test_meld_examples(self):
        kind, tiles, source, called = decode_meld(10794)
        self.assertEqual(kind, "pon")
        self.assertEqual({tid // 4 for tid in tiles}, {7})
        self.assertEqual(source, 2)
        self.assertEqual(called // 4, 7)
        kind, tiles, source, called = decode_meld(49225)
        self.assertEqual((kind, source, called // 4), ("pon", 1, 32))
        kind, tiles, source, called = decode_meld(15915)
        self.assertEqual((kind, source, called // 4), ("pon", 3, 10))
        kind, tiles, source, called = decode_meld(15923)
        self.assertEqual(kind, "kakan")
        self.assertEqual(called // 4, 10)
        self.assertEqual(len(tiles), 4)
        kind, tiles, source, called = decode_meld(14391)
        self.assertEqual(kind, "chi")
        self.assertEqual(source, 3)
        self.assertEqual(tuple(sorted(tid // 4 for tid in tiles)), (4, 5, 6))

    def test_wait_shapes_and_points(self):
        ryanmen = _ids([1, 2, 4, 5, 6, 6, 7, 8, 9, 10, 11, 18, 18])
        row = threat_target(*_table(ryanmen))[0]
        self.assertEqual(row[0], 0.0)
        self.assertEqual(row[1:6], (1.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(row[6], 2.0)
        self.assertEqual(row[7], 1000 / POINT_UNIT)
        kanchan = threat_target(*_table(_ids([0, 2, 4, 5, 6, 6, 7, 8, 9, 10, 11, 26, 26])))[0]
        self.assertEqual(kanchan[1:6], (0.0, 1.0, 0.0, 0.0, 0.0))
        penchan = threat_target(*_table(_ids([0, 1, 4, 5, 6, 6, 7, 8, 9, 10, 11, 26, 26])))[0]
        self.assertEqual(penchan[1:6], (0.0, 0.0, 1.0, 0.0, 0.0))
        shanpon = threat_target(*_table(_ids([0, 0, 1, 1, 4, 5, 6, 6, 7, 8, 9, 10, 11])))[0]
        self.assertEqual(shanpon[1:6], (0.0, 0.0, 0.0, 1.0, 0.0))
        self.assertEqual(shanpon[6], 2.0)
        tanki = threat_target(*_table(_ids([4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 26])))[0]
        self.assertEqual(tanki[1:6], (0.0, 0.0, 0.0, 0.0, 1.0))
        self.assertEqual(tanki[6], 1.0)

    def test_dead_wait_is_not_marked(self):
        hand = _ids([1, 2, 4, 5, 6, 6, 7, 8, 9, 10, 11, 18, 18])
        river = [0, 1, 2, 3, 12, 13, 14, 15]
        row = threat_target(*_table(hand, river))[0]
        self.assertEqual(row, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_closed_hand_stays_out_of_the_table(self):
        table, hands = _table(_ids([1, 2, 4, 5, 6, 6, 7, 8, 9, 10, 11, 18, 18]))
        before = public_table(table, 0)
        label = threat_target(table, hands)
        hands[1], hands[2] = hands[2], hands[1]
        self.assertEqual(public_table(table, 0), before)
        self.assertNotEqual(threat_target(table, hands), label)

    def test_live_wall_follows_the_simulator(self):
        text = """<mjloggm ver="2.3"><GO type="169" lobby="0"/>
<INIT seed="0,0,0,1,1,108" ten="250,250,250,250" oya="0"
 hai0="4,5,6,16,20,24,28,32,36,40,44,72,76"
 hai1="8,9,10,12,13,14,48,52,56,60,64,80,84"
 hai2="1,2,3,7,11,15,18,19,22,23,26,27,30"
 hai3="33,34,35,37,38,39,41,42,43,45,46,47,50"/>
<T54/><D4/><U55/><E8/></mjloggm>"""
        decisions, errors = read_match(text)
        self.assertEqual(errors, 0)
        self.assertEqual(len(decisions), 2)
        self.assertIsInstance(decisions[0], Decision)
        self.assertEqual(decisions[0].table.context[75], 69.0)
        self.assertEqual(decisions[1].table.context[75], 68.0)
        self.assertEqual(decisions[0].view.kind(decisions[0].shown), 1)
        self.assertEqual(len(decisions[0].table.context), 154)
        self.assertEqual(len(decisions[0].table.seats[0]), 71)

    def test_paired_update_lowers_the_margin(self):
        text = """<mjloggm ver="2.3"><GO type="169" lobby="0"/>
<INIT seed="0,0,0,1,1,108" ten="250,250,250,250" oya="0"
 hai0="4,5,6,16,20,24,28,32,36,40,44,72,76"
 hai1="8,9,10,12,13,14,48,52,56,60,64,80,84"
 hai2="1,2,3,7,11,15,18,19,22,23,26,27,30"
 hai3="33,34,35,37,38,39,41,42,43,45,46,47,50"/>
<T54/><D4/><U55/><E8/></mjloggm>"""
        item = read_match(text)[0][0]
        net = JudgmentNet(learning=True, seed=0)
        target = torch.tensor(item.target, dtype=torch.float32)
        before, _ = net.pair_values(item.view, item.shown, item.table, target)
        for _ in range(25):
            net.learn_pair(item.view, item.shown, item.table, target, 0.0)
        after, _ = net.pair_values(item.view, item.shown, item.table, target)
        self.assertLess(after, before)

    def test_riichi_is_labeled_before_declaration(self):
        text = """<mjloggm><GO type="169"/>
<INIT seed="0,0,0,1,1,109" ten="250,250,250,250" oya="0"
 hai0="32,34,110,111,112,113,116,117,121,122,124,126,129"
 hai1="3,4,6,11,22,26,27,28,35,57,62,70,108"
 hai2="25,29,53,64,69,71,77,83,89,91,125,131,135"
 hai3="0,19,20,43,54,75,97,103,107,114,123,127,130"/>
<T7/><REACH who="0" step="1"/><D7/><REACH who="0" step="2" ten="240,250,250,250"/>
<U55/><E55/></mjloggm>"""
        (before, after), errors = read_match(text)
        self.assertEqual(errors, 0)
        self.assertTrue(before.shown.riichi)
        self.assertEqual(before.table.context[74], 0)
        self.assertEqual(after.table.context[74], 1)
        self.assertEqual(after.table.seats[-1][68], 1)

    def test_chi_and_top3_features(self):
        from simulator.top3_data import _rows

        text = """<mjloggm><GO type="169"/>
<INIT seed="0,0,0,1,1,108" ten="250,250,250,250" oya="0"
 hai0="4,5,6,16,20,24,28,32,36,40,44,72,76"
 hai1="8,9,10,12,13,14,18,52,21,60,64,80,84"
 hai2="1,2,3,7,11,15,48,19,22,23,26,27,30"
 hai3="33,34,35,37,38,39,41,42,43,45,46,47,50"/>
<T54/><D24/><N who="1" m="14391"/><E8/></mjloggm>"""
        (before, after), errors = read_match(text, labels=False)
        self.assertEqual(errors, 0)
        self.assertEqual(after.table.context[75], before.table.context[75])
        self.assertIsNone(after.view.draw)
        self.assertEqual(after.view.visible[4:7], [1, 1, 1])
        rows, label = _rows(after)
        self.assertEqual(rows.shape, (len(after.view.actions), 448))
        self.assertEqual(after.view.actions[label], after.shown)

    def test_three_player_log_is_skipped(self):
        text = '<mjloggm ver="2.3"><GO type="185" lobby="0"/></mjloggm>'
        decisions, errors = read_match(text)
        self.assertEqual(decisions, [])
        self.assertEqual(errors, 0)


if __name__ == "__main__":
    unittest.main()
