"""向听、默听概率和一局能打完。"""

import random
import unittest

import torch

from simulator.agent import FEATURE_SCALE, Expectimax, Greedy, JudgmentNet, LinearQ, TurnView, play_hand
from simulator.game import Discard
from simulator.belief import SeatBelief, wait_rate
from simulator.features import DIM, START, vector
from simulator.game import Game
from simulator.reading import classify, readings
from simulator.shanten import shanten


class ShantenTests(unittest.TestCase):
    def test_tenpai_and_win(self):
        counts = [0] * 34
        for kind in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
            counts[kind] += 1
        self.assertEqual(shanten(counts), 0)
        counts[12] += 1
        self.assertEqual(shanten(counts), -1)


class BeliefTests(unittest.TestCase):
    def test_ryanmen_suji_dies_when_the_mate_is_furiten(self):
        remaining = [1] * 34
        furiten = {3}
        self.assertEqual(wait_rate(0, furiten, remaining, True), 0.0)
        self.assertEqual(wait_rate(6, furiten, remaining, True), 0.0)
        self.assertGreater(wait_rate(4, furiten, remaining, True), 0.0)

    def test_riichi_removes_not_tenpai(self):
        belief = SeatBelief()
        belief.see_discard(0)
        belief.see_riichi()
        self.assertEqual(belief.prob[0], 0.0)
        self.assertAlmostEqual(sum(belief.prob), 1.0)

    def test_furiten_tile_cannot_deal_in(self):
        from simulator.belief import deal_in_prob

        belief = SeatBelief()
        belief.see_riichi()
        remaining = [1] * 34
        self.assertEqual(deal_in_prob(belief, 4, {4}, remaining), 0.0)


def _sample_vector(kind: int, riichi: bool = False, distance: int = 1, counts=None):
    zeros = [0] * 34
    blank = [0.0] * 34
    counts = zeros if counts is None else counts
    return vector(
        kind,
        False,
        riichi,
        False,
        counts,
        4,
        zeros,
        distance,
        False,
        0.2,
        1000.0,
        [0.0, 0.1, 0.0],
        [False, True, False],
        zeros,
        zeros,
        [zeros, zeros[:], zeros],
        blank,
        blank,
        0,
        [(0.05, 0.03, 0.0), (0.2, 0.1, 1.0), (0.0, 0.0, 0.0)],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.5,
        0.0,
        1.0,
        27,
        27,
    )


class FeatureTests(unittest.TestCase):
    def test_each_discard_and_riichi_has_its_own_coordinate(self):
        man = _sample_vector(0)
        pin = _sample_vector(4)
        declared = _sample_vector(0, riichi=True)
        self.assertEqual(len(man), DIM)
        self.assertEqual(man[START["discard"]], 1.0)
        self.assertEqual(sum(man[START["discard"] : START["discard"] + 34]), 1.0)
        self.assertEqual(pin[START["discard"] + 4], 1.0)
        self.assertNotEqual(man, pin)
        self.assertEqual(declared[START["riichi_discard"]], 1.0)
        self.assertEqual(man[START["riichi_discard"]], 0.0)
        self.assertEqual(man[START["shanten_discard"] + 34], 1.0)
        held = [0] * 34
        held[0] = 3
        hand = _sample_vector(1, counts=held)
        base = START["hand"]
        self.assertEqual(hand[base], 1.0)
        self.assertEqual(hand[base + 34], 1.0)
        self.assertEqual(hand[base + 68], 1.0)
        self.assertEqual(hand[base + 102], 0.0)
        self.assertEqual(hand[START["opp_deal"] + 34 + 1], 0.1)


class ReadingTests(unittest.TestCase):
    def test_overlapping_ryanmen_both_remain(self):
        counts = [0] * 34
        for kind in (1, 2, 3, 4, 5, 12, 13, 14, 21, 22, 23):
            counts[kind] = 1
        counts[8] = 2
        standard = [reading for reading in readings(counts, 4) if reading.form == "standard"]
        anchors = {block[1] for reading in standard for block in reading.blocks if block[0] == "ryanmen"}
        self.assertIn(1, anchors)
        self.assertIn(4, anchors)
        self.assertGreater(len(standard), 1)

    def test_suji_and_genbutsu_stay_separate(self):
        remaining = [4] * 34
        suji = classify(1, 0, {3}, remaining, 0.2, 0.7, 0.1, False)
        self.assertTrue(suji.suji)
        self.assertFalse(suji.genbutsu)
        self.assertFalse(suji.ryanmen_wait)
        genbutsu = classify(1, 3, {3}, remaining, 0.0, 0.62, 0.38, True)
        self.assertTrue(genbutsu.genbutsu)
        self.assertFalse(genbutsu.suji)

    def test_wall_is_not_suji(self):
        remaining = [4] * 34
        remaining[1] = 0
        wall = classify(1, 0, set(), remaining, 0.2, 0.7, 0.1, False)
        self.assertTrue(wall.wall)
        self.assertFalse(wall.suji)
        self.assertFalse(wall.ryanmen_wait)


class ModeTests(unittest.TestCase):
    def test_same_hand_changes_with_the_table(self):
        from simulator.hocche import pose

        hand = "2m 3m 4m 5m 6m 7m 4p 5p 6p 3s 4s 5s 8s 1m"
        river = {2: "9p 9s E S W P F C 1m"}

        def labeled(game):
            actions = [action for action in game.legal_actions(0) if isinstance(action, Discard)]
            return TurnView(game, 0, actions).mode()

        self.assertEqual(labeled(pose(hand)), "进攻")
        self.assertEqual(labeled(pose(hand, river, (2,))), "平衡")
        self.assertEqual(labeled(pose(hand, river, (2,), scores=[42000, 20000, 20000, 20000], kyoku=4)), "防守")

    def test_learner_follows_the_shown_tile(self):
        from simulator.hocche import pose

        hand = "2m 3m 4m 5m 6m 7m 4p 5p 6p 3s 4s 5s 8s 1m"
        river = {2: "9p 9s E S W P F C 1m"}
        game = pose(hand, river, (2,), scores=[42000, 20000, 20000, 20000], kyoku=4)
        actions = [action for action in game.legal_actions(0) if isinstance(action, Discard)]
        view = TurnView(game, 0, actions)
        self.assertEqual(view.mode(), "防守")
        shown = next(action for action in actions if view.kind(action) == 25 and not action.riichi)
        others = [view.features(action) for action in actions if action != shown]
        learner = LinearQ(training=True, rng=random.Random(0))
        for _ in range(30):
            learner.learn(view.features(shown), others)
        learner.training = False
        chosen = learner.choose(view)
        self.assertEqual(chosen.uid, shown.uid)
        self.assertFalse(chosen.riichi)


class NetTests(unittest.TestCase):
    def test_heads_have_separate_weights(self):
        net = JudgmentNet(seed=0)
        groups = [
            net.seat,
            net.shanten_head,
            net.shape_head,
            net.width_head,
            net.point_head,
            net.context,
            net.discard,
        ]
        identities = [{id(parameter) for parameter in module.parameters()} for module in groups]
        for left in range(len(identities)):
            for right in range(left + 1, len(identities)):
                self.assertTrue(identities[left].isdisjoint(identities[right]))

    def test_layer1_ignores_closed_hands(self):
        from simulator.game import River
        from simulator.hocche import pose
        from simulator.net import public_table
        from simulator.tiles import parse_tile

        game = pose("2m 3m 4m 5m 6m 7m 4p 5p 6p 3s 4s 5s 8s 1m")
        before = public_table(game, 0)
        for seat in range(4):
            random.shuffle(game.players[seat].hand)
        self.assertEqual(public_table(game, 0), before)
        net = JudgmentNet(seed=0)
        same = net.threats(before)
        game.players[1].river.append(River(parse_tile("9m", 999)))
        other = net.threats(public_table(game, 0))
        self.assertFalse(torch.allclose(same, other))

    def test_save_roundtrip(self):
        from pathlib import Path

        first = JudgmentNet(seed=0)
        path = Path(__file__).with_name("_student_roundtrip.pt")
        first.save(path)
        second = JudgmentNet(seed=1)
        second.load(path)
        path.unlink()
        for left, right in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(left, right))

    def test_threat_loss_falls(self):
        from simulator.hocche import pose
        from simulator.net import public_table

        table = public_table(pose("2m 3m 4m 5m 6m 7m 4p 5p 6p 3s 4s 5s 8s 1m"), 0)
        net = JudgmentNet(learning=True, seed=0)
        target = torch.ones(3, 8)
        before = float(torch.nn.functional.mse_loss(net.threats(table), target))
        for _ in range(40):
            net.learn_threat(table, target)
        after = float(torch.nn.functional.mse_loss(net.threats(table), target))
        self.assertLess(after, before)

    def test_shown_discard_moves_ahead(self):
        from simulator.hocche import pose

        hand = "2m 3m 4m 5m 6m 7m 4p 5p 6p 3s 4s 5s 8s 1m"
        game = pose(hand)
        actions = [action for action in game.legal_actions(0) if isinstance(action, Discard)]
        view = TurnView(game, 0, actions)
        shown = next(action for action in actions if view.kind(action) == 25 and not action.riichi)
        net = JudgmentNet(learning=True, seed=0)

        def gap():
            scores = {action.uid: float(net.forward(view.candidate(action))) for action in actions if not action.riichi}
            others = [value for uid, value in scores.items() if uid != shown.uid]
            return scores[shown.uid] - max(others)

        before = gap()
        for _ in range(40):
            net.learn(view, shown)
        self.assertGreater(gap(), before)
        self.assertGreater(gap(), 0.0)

    def test_hand_conserves_points(self):
        game = Game(rng=random.Random(4))
        play_hand(game, [JudgmentNet(seed=1), JudgmentNet(seed=2), JudgmentNet(seed=3), JudgmentNet(seed=4)])
        self.assertTrue(game.finished)
        self.assertEqual(sum(game.scores) + 1000 * game.sticks, 100000)


class SearchTests(unittest.TestCase):
    def _choose(self, game):
        actions = [action for action in game.legal_actions(0) if isinstance(action, Discard)]
        view = TurnView(game, 0, actions)
        action = Expectimax().choose(view)
        tile = next(tile for tile in game.players[0].hand if tile.uid == action.uid)
        return tile.name(), action.riichi, view._core_of(action)["distance"]

    def test_no_yaku_kanchan_keeps_riichi(self):
        from simulator.hocche import pose

        name, riichi, distance = self._choose(pose("1m 2m 3m 7m 9m 9m 4p 6p 2s 3s 4s 6s 7s 8s"))
        self.assertEqual(name, "7m")
        self.assertTrue(riichi)
        self.assertLessEqual(distance, 0)

    def test_yaku_stays_dama_against_riichi(self):
        from simulator.hocche import pose

        hand = "2m 3m 4m 5m 6m 7m 2p 3p 4p 5p 5p 6s 7s 9s"
        river = {1: "1m 9m 1p 9p 1s 9s E S W 4m"}
        name, riichi, distance = self._choose(pose(hand, river, (1,)))
        self.assertFalse(riichi)
        self.assertLessEqual(distance, 0)
        self.assertEqual(name, "9s")

    def test_short_wall_yaku_stays_dama(self):
        from simulator.hocche import pose

        hand = "2m 3m 4m 5m 6m 7m 3p 4p 5p 6s 7s 8s 2s 9p"
        name, riichi, distance = self._choose(pose(hand, kyoku=5, wall=8))
        self.assertEqual(name, "9p")
        self.assertFalse(riichi)
        self.assertLessEqual(distance, 0)


class UpdateTests(unittest.TestCase):
    def test_taken_action_moves_with_the_reward(self):
        learner = LinearQ()
        chosen = [1.0, 1.0, 0.0]
        other = [1.0, 0.0, 1.0]
        learner.update(chosen, [chosen, other], 1000.0, None)
        step = learner.alpha * 1000.0 / FEATURE_SCALE
        self.assertAlmostEqual(learner.weights.get(0, 0.0), step)
        self.assertAlmostEqual(learner.weights.get(1, 0.0), step)
        self.assertEqual(learner.weights.get(2, 0.0), 0.0)

    def test_next_value_is_the_best_q(self):
        learner = LinearQ()
        learner.weights[2] = 1000.0
        chosen = [1.0, 0.0, 0.0]
        other = [0.0, 1.0, 0.0]
        nxt = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
        learner.update(chosen, [chosen, other], 0.0, nxt)
        nxt_q = 1000.0 / FEATURE_SCALE
        step = learner.alpha * (learner.gamma * nxt_q) / FEATURE_SCALE
        self.assertAlmostEqual(learner.weights.get(0, 0.0), step)
        self.assertEqual(learner.weights.get(1, 0.0), 0.0)


class PlayTests(unittest.TestCase):
    def test_greedy_hand_conserves_points(self):
        game = Game(rng=random.Random(1))
        play_hand(game, [Greedy(), Greedy(), Greedy(), Greedy()])
        self.assertTrue(game.finished)
        self.assertEqual(sum(game.scores) + 1000 * game.sticks, 100000)

    def test_expectimax_hand_conserves_points(self):
        game = Game(rng=random.Random(2))
        play_hand(game, [Expectimax(), Greedy(), Greedy(), Greedy()])
        self.assertTrue(game.finished)
        self.assertEqual(sum(game.scores) + 1000 * game.sticks, 100000)

    def test_q_learns_from_zero_on_one_hand(self):
        learner = LinearQ(training=True, epsilon=1.0, rng=random.Random(3))
        game = Game(rng=random.Random(3))
        play_hand(game, [learner, Greedy(), Greedy(), Greedy()])
        self.assertTrue(game.finished)
        self.assertTrue(learner.weights)
        self.assertEqual(sum(game.scores) + 1000 * game.sticks, 100000)


if __name__ == "__main__":
    unittest.main()
