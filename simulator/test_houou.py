"""用合成牌谱离线验证凤凰卓加载、整场划分及各个模型的输入。"""

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from riichienv import RiichiEnv

from simulator.houou import deal_key, iter_games, select_games, unique_games
from simulator.imitate import _pack
from simulator.tenhou import ParseError, read_match, read_mjai
from simulator.top3_data import pack_log


def jsonl(events):
    return "\n".join(json.dumps(event) for event in events)


def sample(seed=0):
    env = RiichiEnv()
    env.reset(seed=seed)
    events = env.mjai_log
    events.extend([
        {"type": "dahai", "actor": 0, "pai": events[-1]["pai"], "tsumogiri": True},
        {"type": "end_kyoku"}, {"type": "end_game"},
    ])
    return dict(game_id=str(seed), source="nanfeng", aka_flag=True, kyoku_first=0, events=jsonl(events))


class HououTests(unittest.TestCase):
    def test_filter_and_deduplicate_variant(self):
        row = sample()
        events = [json.loads(line) for line in row["events"].splitlines()]
        events[1]["tehais"][0].reverse()
        other = dict(row, source="dataset", game_id="alternate", events=jsonl(events))
        self.assertEqual(deal_key(row["events"]), deal_key(other["events"]))
        games = list(unique_games([dict(row, kyoku_first=4), dict(row, aka_flag=False), row, other]))
        self.assertEqual([g.game_id for g in games], ["0"])
        self.assertEqual(games[0].split, next(unique_games([other])).split)

    def test_local_parquet_and_fixed_partitions(self):
        rows = [sample(seed) for seed in range(80)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path)
            self.assertEqual(len(list(iter_games(path))), 80)
            train, val, test = select_games(2, 1, 1, path=folder)
            self.assertEqual([g.split for g in train + val + test], ["train", "train", "val", "test"])
            more, again_val, again_test = select_games(3, 1, 1, path=path)
            self.assertEqual((more[:2], again_val, again_test), (train, val, test))
            extra, _, _ = select_games(1, 0, 0, exclude=[g.game_id for g in train], path=path)
            self.assertEqual(extra, more[2:])
            self.assertEqual(select_games(1, 0, 0, exclude=[g.deal for g in train], path=path)[0], extra)
            with self.assertRaises(ValueError):
                select_games(100, path=path)

    def test_features_and_privacy(self):
        game = next(unique_games([sample()]))
        decisions, failures = read_mjai(game.events)
        self.assertEqual((len(decisions), failures), (1, 0))
        decision = decisions[0]
        self.assertEqual(len(decision.target), 3)
        self.assertEqual(len(decision.target[0]), 8)
        self.assertEqual(_pack(decisions)[0][0].shape[1], 438)
        rows, failures = pack_log(game)
        self.assertEqual(failures, 0)
        self.assertEqual(rows[0][0].shape[1], 448)
        self.assertEqual(decision.view.actions[rows[0][1]], decision.shown)
        events = [json.loads(line) for line in game.events.splitlines()]
        hands = events[1]["tehais"]
        hands[1], hands[2] = hands[2], hands[1]
        other = read_mjai(jsonl(events), labels=False)[0][0]
        self.assertEqual(decision.table, other.table)
        self.assertEqual(decision.view.visible, other.view.visible)
        self.assertEqual(other.target, ((0.0,) * 8,) * 3)

    def test_bad_hand_does_not_pollute_next(self):
        events = [json.loads(line) for line in sample()["events"].splitlines()]
        bad_hand = events[1:-2] + [{"type": "reach", "actor": 1}, {"type": "end_kyoku"}]
        decisions, errors = read_mjai(jsonl(events[:1] + bad_hand + events[1:]))
        self.assertEqual((len(decisions), errors), (1, 1))
        with self.assertRaises(ParseError):
            read_mjai(jsonl(events[:-1]))

    def test_xml_and_mjai_generate_same_riichi_example(self):
        from riichienv.convert import tid_to_mjai

        hands = [
            [32, 34, 110, 111, 112, 113, 116, 117, 121, 122, 124, 126, 129],
            [3, 4, 6, 11, 22, 26, 27, 28, 35, 57, 62, 70, 108],
            [25, 29, 53, 64, 69, 71, 77, 83, 89, 91, 125, 131, 135],
            [0, 19, 20, 43, 54, 75, 97, 103, 107, 114, 123, 127, 130],
        ]
        attrs = " ".join(f'hai{i}="{",".join(map(str, hand))}"' for i, hand in enumerate(hands))
        xml = f"""<mjloggm><INIT seed="0,0,0,1,1,109" ten="250,250,250,250" oya="0" {attrs}/>
<T7/><REACH who="0" step="1"/><D7/><REACH who="0" step="2"/><U55/><E55/></mjloggm>"""
        events = [
            {"type": "start_game"},
            {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "oya": 0, "honba": 0,
             "kyotaku": 0, "scores": [25000] * 4, "dora_marker": "E",
             "tehais": [[tid_to_mjai(t) for t in hand] for hand in hands]},
            {"type": "tsumo", "actor": 0, "pai": "2m"},
            {"type": "reach", "actor": 0},
            {"type": "dahai", "actor": 0, "pai": "2m", "tsumogiri": True},
            {"type": "reach_accepted", "actor": 0},
            {"type": "tsumo", "actor": 1, "pai": "5p"},
            {"type": "dahai", "actor": 1, "pai": "5p", "tsumogiri": True},
            {"type": "end_kyoku"}, {"type": "end_game"},
        ]
        original, _ = read_match(xml)
        replay, errors = read_mjai(jsonl(events))
        self.assertEqual((len(replay), errors), (2, 0))
        self.assertTrue(replay[0].shown.riichi)
        self.assertEqual(replay[0].table.context[74], 0)
        self.assertEqual(replay[1].table.context[74], 1)
        for left, right in zip(original, replay, strict=True):
            self.assertEqual(left.shown, right.shown)
            self.assertEqual(left.view.actions, right.view.actions)
            self.assertEqual(left.table, right.table)
            self.assertEqual(left.target, right.target)


if __name__ == "__main__":
    unittest.main()
