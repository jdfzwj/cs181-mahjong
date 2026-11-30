import random
import unittest

from simulator.game import Chi, Discard, Game, HandResult, Pass, Ron, Tsumo, WinRecord, _chi_forbid
from simulator.hand import chuuren_extra, is_chiitoitsu, is_kokushi
from simulator.match import Match, random_policy
from simulator.score import ron_points, tsumo_points
from simulator.tiles import Tile, parse_tiles
from simulator.yaku import MeldView, ScoreContext, score_hand


class Bag:
    def __init__(self):
        self.left = [4] * 34
        self.aka = {4, 13, 22}
        self.uid = 1

    def take(self, spec: str) -> list[Tile]:
        return [self._one(part) for part in spec.split()]

    def take_n(self, n: int) -> list[Tile]:
        tiles = []
        kind = 0
        while len(tiles) < n:
            if self.left[kind] == 0:
                kind = (kind + 1) % 34
                continue
            aka = kind in self.aka
            self.left[kind] -= 1
            if aka:
                self.aka.remove(kind)
            tiles.append(Tile(kind, aka, self.uid))
            self.uid += 1
            kind = (kind + 1) % 34
        return tiles

    def rest(self) -> list[Tile]:
        tiles = []
        for kind in range(34):
            while self.left[kind]:
                aka = kind in self.aka
                self.left[kind] -= 1
                if aka:
                    self.aka.remove(kind)
                tiles.append(Tile(kind, aka, self.uid))
                self.uid += 1
        return tiles

    def _one(self, part: str) -> Tile:
        aka = part.endswith("*")
        text = part[:-1] if aka else part
        if text in "ESWNPFC":
            kind = "ESWNPFC".index(text) + 27
        else:
            kind = "mps".index(text[1]) * 9 + int(text[0]) - 1
        if aka and kind not in (4, 13, 22):
            raise AssertionError(part)
        if self.left[kind] <= 0 or (aka and kind not in self.aka):
            raise AssertionError(part)
        self.left[kind] -= 1
        if aka:
            self.aka.remove(kind)
        tile = Tile(kind, aka, self.uid)
        self.uid += 1
        return tile


def _pass_window(game: Game) -> None:
    while game.phase in ("call", "chankan") and not game.finished:
        game.act(game.actors()[0], Pass())


def deal_wall(hands: list[list[Tile]], draw: Tile, bag: Bag) -> list[Tile]:
    dealt = []
    for index in range(13):
        for player in range(4):
            dealt.append(hands[player][index])
    rest = bag.rest()
    wall = dealt + [draw] + rest
    if len(wall) != 136:
        raise AssertionError(len(wall))
    return wall


def score_spec(spec: str, win: str, **flags):
    tiles = parse_tiles(spec)
    win_tile = parse_tiles(win, start_uid=100)[0]
    counts = [0] * 34
    for tile in tiles:
        counts[tile.kind] += 1
    ctx = ScoreContext(
        win_kind=win_tile.kind,
        is_tsumo=flags.get("tsumo", False),
        seat_wind=flags.get("seat", 27),
        round_wind=flags.get("round", 27),
        riichi=flags.get("riichi", False),
        double_riichi=flags.get("double_riichi", False),
        ippatsu=flags.get("ippatsu", False),
        rinshan=flags.get("rinshan", False),
        chankan=flags.get("chankan", False),
        haitei=flags.get("haitei", False),
        houtei=flags.get("houtei", False),
        tenhou=flags.get("tenhou", False),
        chiihou=flags.get("chiihou", False),
        dora_indicators=tuple(flags.get("dora", ())),
        ura_indicators=tuple(flags.get("ura", ())),
        aka=sum(1 for tile in tiles if tile.aka),
        open_melds=tuple(flags.get("melds", ())),
        flexible_win=flags.get("flexible", False),
    )
    return score_hand(counts, [tile.kind for tile in tiles], ctx)


class ScoreTests(unittest.TestCase):
    def test_no_kiriage_table(self):
        self.assertEqual(ron_points(4, 30, 0, False), 7700)
        self.assertEqual(ron_points(4, 30, 0, True), 11600)
        self.assertEqual(ron_points(3, 60, 0, False), 7700)
        self.assertEqual(tsumo_points(4, 30, 0, True), (3900, 3900))
        self.assertEqual(tsumo_points(4, 30, 0, False), (3900, 2000))
        self.assertEqual(ron_points(5, 30, 0, False), 8000)
        self.assertEqual(ron_points(4, 40, 0, False), 8000)
        self.assertEqual(ron_points(1, 0, 1, False), 32000)
        self.assertEqual(ron_points(1, 0, 1, True), 48000)
        self.assertEqual(ron_points(1, 0, 2, False), 64000)
        self.assertEqual(tsumo_points(1, 0, 1, False), (16000, 8000))

    def test_pinfu_tanyao_tsumo_is_20_fu(self):
        hand = "2m 3m 4m 4m 5m 6m 6m 7m 8m 2p 3p 4p 5s 5s"
        scored = score_spec(hand, "2m", tsumo=True)
        names = dict(scored.yaku)
        self.assertEqual(names["平和"], 1)
        self.assertEqual(names["断幺九"], 1)
        self.assertEqual(names["门前清自摸和"], 1)
        self.assertEqual(scored.fu, 20)
        self.assertEqual(scored.han, 3)
        self.assertEqual(tsumo_points(scored.han, scored.fu, 0, False), (1300, 700))

    def test_riichi_pinfu_tanyao_ippatsu_ron_is_7700(self):
        hand = "2m 3m 4m 4m 5m 6m 6m 7m 8m 2p 3p 4p 5s 5s"
        scored = score_spec(hand, "2m", riichi=True, ippatsu=True)
        self.assertEqual(scored.han, 4)
        self.assertEqual(scored.fu, 30)
        self.assertEqual(scored.limit, "")
        self.assertEqual(ron_points(scored.han, scored.fu, 0, False), 7700)

    def test_chiitoitsu_fu_and_ryanpeikou_beats_it(self):
        mixed = "1m 1m 2m 2m 3m 3m 4p 4p 5p 5p 6s 6s 7s 7s"
        scored = score_spec(mixed, "7s")
        self.assertEqual(dict(scored.yaku)["七对子"], 2)
        self.assertEqual(scored.fu, 25)
        self.assertEqual(ron_points(scored.han, scored.fu, 0, False), 1600)
        pure = "1m 1m 2m 2m 3m 3m 4m 4m 5m 5m 6m 6m 7m 7m"
        self.assertTrue(is_chiitoitsu([2 if i < 7 else 0 for i in range(34)]))
        scored = score_spec(pure, "7m")
        names = dict(scored.yaku)
        self.assertIn("平和", names)
        self.assertIn("二杯口", names)
        self.assertIn("清一色", names)
        self.assertNotIn("七对子", names)
        self.assertEqual(scored.han, 10)
        self.assertEqual(scored.limit, "倍满")

    def test_dora_is_not_a_yaku(self):
        hand = "1m 2m 3m 4m 5m 6m 2p 3p 4p 6p 7p 8p 5s 5s"
        self.assertIsNone(score_spec(hand, "5s", dora=(4,)))
        aka = "1m 2m 3m 4m 5m 6m 2p 3p 4p 6p 7p 8p 5s 5s*"
        self.assertIsNone(score_spec(aka, "5s"))

    def test_open_tanyao(self):
        hand = "2m 3m 4m 5m 6m 7m 4p 5p 6p 8s 8s"
        meld = MeldView("pon", (10, 10, 10))
        scored = score_spec(hand, "8s", melds=(meld,))
        self.assertEqual([name for name, _ in scored.yaku], ["断幺九"])
        self.assertEqual(scored.han, 1)

    def test_double_wind_triplet_and_pair(self):
        triplet = "2m 3m 4m 5m 6m 7m 2p 3p 4p E E E 5s 5s"
        scored = score_spec(triplet, "2m", seat=27, round=27)
        names = dict(scored.yaku)
        self.assertEqual(names["役牌场风"], 1)
        self.assertEqual(names["役牌自风"], 1)
        self.assertEqual(scored.fu, 40)
        self.assertEqual(ron_points(scored.han, scored.fu, 0, False), 2600)
        pair = "1m 1m 1m 2m 3m 4m 5m 6m 7m 2p 3p 4p E E"
        scored = score_spec(pair, "2m", seat=27, round=27, riichi=True)
        names = dict(scored.yaku)
        self.assertEqual(list(names), ["立直"])
        self.assertEqual(scored.fu, 50)
        self.assertEqual(ron_points(scored.han, scored.fu, 0, False), 1600)

    def test_kokushi_and_thirteen(self):
        single = "1m 9m 1p 9p 1s 9s E E S W N P F C"
        scored = score_spec(single, "9s")
        self.assertEqual(scored.yaku, [("国士无双", 1)])
        self.assertEqual(scored.yakuman, 1)
        thirteen = "1m 9m 1p 9p 1s 9s E S W N P F C 9s"
        scored = score_spec(thirteen, "9s")
        self.assertEqual(scored.yaku, [("国士无双十三面", 2)])
        self.assertEqual(scored.yakuman, 2)

    def test_tenhou_promotes_suuankou_to_triple(self):
        hand = "1m 1m 1m 2m 2m 2m 3m 3m 3m 4m 4m 4m 5m 5m"
        scored = score_spec(hand, "5m", tsumo=True, tenhou=True, flexible=True)
        names = dict(scored.yaku)
        self.assertEqual(names["天和"], 1)
        self.assertEqual(names["四暗刻单骑"], 2)
        self.assertEqual(scored.yakuman, 3)

    def test_chuuren_shape(self):
        counts = [0] * 34
        counts[0] = 4
        for i in range(1, 8):
            counts[i] = 1
        counts[8] = 3
        self.assertEqual(chuuren_extra(tuple(counts)), 0)


class RuleFlowTests(unittest.TestCase):
    def test_chi_kuikae_tiles(self):
        self.assertEqual(_chi_forbid(3, 4, 5), {3, 6})
        self.assertEqual(_chi_forbid(5, 3, 4), {2, 5})
        self.assertEqual(_chi_forbid(4, 3, 5), {4})

    def test_tenhou_payments_and_conservation(self):
        bag = Bag()
        dealer = bag.take("2m 3m 4m 4m 5m 6m 6m 7m 8m 2p 3p 4p 5s")
        draw = bag.take("5s")[0]
        hands = [dealer, bag.take_n(13), bag.take_n(13), bag.take_n(13)]
        game = Game(wall=deal_wall(hands, draw, bag))
        self.assertIn(Tsumo(), game.legal_actions(0))
        game.act(0, Tsumo())
        self.assertEqual(game.scores, [73000, 9000, 9000, 9000])
        self.assertEqual(sum(game.scores) + 1000 * game.sticks, 100000)
        self.assertEqual(game.result.wins[0].score.yaku, [("天和", 1)])

    def test_riichi_declaration_discard_does_not_pay_stick_if_ron(self):
        bag = Bag()
        dealer = bag.take("9m 9m E E S S W W N N P P F")
        south = bag.take("3m 4m 4m 5m 6m 6m 7m 8m 2p 3p 4p 5s 5s")
        draw = bag.take("2m")[0]
        hands = [dealer, south, bag.take_n(13), bag.take_n(13)]
        game = Game(wall=deal_wall(hands, draw, bag))
        tile = next(item for item in game.players[0].hand if item.name() == "2m")
        discard = next(
            action for action in game.legal_actions(0)
            if getattr(action, "uid", None) == tile.uid and getattr(action, "riichi", False)
        )
        game.act(0, discard)
        self.assertIn(Ron(), game.legal_actions(1))
        game.act(1, Ron())
        self.assertEqual(game.sticks, 0)
        self.assertFalse(game.players[0].riichi)
        paid = ron_points(game.result.wins[0].score.han, game.result.wins[0].score.fu, 0, False)
        self.assertEqual(game.scores[0], 25000 - paid)
        self.assertEqual(game.scores[1], 25000 + paid)
        self.assertEqual(sum(game.scores), 100000)

    def test_kuikae_removes_illegal_discards(self):
        bag = Bag()
        dealer = bag.take("1p 1p 1p 2p 2p 2p 3p 3p 3p 4p 4p 4p 5p")
        south = bag.take("5m 6m 4m 7m 2m 9m 9m 9p 9p 9s 9s E E")
        draw = bag.take("4m")[0]
        hands = [dealer, south, bag.take_n(13), bag.take_n(13)]
        game = Game(wall=deal_wall(hands, draw, bag))
        tile = next(item for item in game.players[0].hand if item.name() == "4m")
        game.act(0, Discard(tile.uid))
        chi = next(action for action in game.legal_actions(1) if isinstance(action, Chi))
        game.act(1, chi)
        names = []
        for action in game.legal_actions(1):
            if isinstance(action, Discard):
                names.append(next(item.name() for item in game.players[1].hand if item.uid == action.uid))
        self.assertNotIn("4m", names)
        self.assertNotIn("7m", names)
        self.assertIn("2m", names)

    def test_temp_furiten_blocks_ron_until_draw(self):
        bag = Bag()
        dealer = bag.take("1m 1m 1m 9m 9m 9m S S S W W W N")
        south = bag.take("2m 1s 1s 2s 2s 3s 3s 4s 4s 6s 6s 8s 9s")
        west = bag.take("3m 4m 4m 5m 6m 6m 7m 8m 2p 3p 4p 5s 5s")
        north = bag.take("9p 9p 9p E E P P F F C C 5p 5p")
        draw = bag.take("2m")[0]
        game = Game(wall=deal_wall([dealer, south, west, north], draw, bag))
        tile = next(item for item in game.players[0].hand if item.name() == "2m")
        game.act(0, Discard(tile.uid))
        self.assertIn(Ron(), game.legal_actions(2))
        _pass_window(game)
        self.assertTrue(game.players[2].temp_furiten)
        self.assertEqual(game.current, 1)
        two = next(item for item in game.players[1].hand if item.name() == "2m")
        game.act(1, Discard(two.uid, False))
        actions = game.legal_actions(2)
        self.assertTrue(any(isinstance(action, Chi) for action in actions))
        self.assertNotIn(Ron(), actions)
        _pass_window(game)
        self.assertEqual(game.current, 2)
        self.assertFalse(game.players[2].temp_furiten)

    def test_riichi_stick_is_paid_when_nobody_rons(self):
        bag = Bag()
        dealer = bag.take("1m 1m 2m 2m 3m 3m 4m 4m 5m 5m 6m 6m 7m")
        draw = bag.take("9s")[0]
        hands = [
            dealer,
            bag.take("1p 1p 1p 2p 2p 2p 3p 3p 3p 4p 4p 4p 5p"),
            bag.take("6p 6p 6p 7p 7p 7p 8p 8p 8p 9p 9p 9p E"),
            bag.take("S S W W N N P P F F C C 1s"),
        ]
        game = Game(wall=deal_wall(hands, draw, bag))
        tile = next(item for item in game.players[0].hand if item.name() == "9s")
        discard = next(
            action for action in game.legal_actions(0)
            if action == Discard(tile.uid, True)
        )
        game.act(0, discard)
        _pass_window(game)
        self.assertTrue(game.players[0].riichi)
        self.assertTrue(game.players[0].double_riichi)
        self.assertTrue(game.players[0].ippatsu)
        self.assertEqual(game.sticks, 1)
        self.assertEqual(game.scores[0], 24000)
        self.assertEqual(sum(game.scores) + 1000 * game.sticks, 100000)

    def test_noten_bappu_one_tenpai(self):
        bag = Bag()
        dealer = bag.take("1m 1m 2m 2m 3m 3m 4m 4m 5m 5m 6m 6m 7m")
        others = [
            bag.take("E E E S S S W W N N P F C"),
            bag.take("6p 6p 6p 7p 7p 7p 8p 8p 8p 9p 9p E S"),
            bag.take("W W N N P P F F C C 1s 2s 3s"),
        ]
        draw = bag.take("8p")[0]
        game = Game(wall=deal_wall([dealer, *others], draw, bag))
        game.live.clear()
        tile = next(item for item in game.players[0].hand if item.name() == "8p")
        game.act(0, Discard(tile.uid, False))
        _pass_window(game)
        self.assertEqual(game.result.reason, "荒牌")
        self.assertEqual(game.result.tenpai, [True, False, False, False])
        self.assertEqual(game.result.nagashi, [False, False, False, False])
        self.assertEqual(game.scores, [28000, 24000, 24000, 24000])

    def test_nagashi_mangan_replaces_noten(self):
        bag = Bag()
        dealer = bag.take("1m 1m 2m 2m 3m 3m 4m 4m 5m 5m 6m 6m 7m")
        others = [
            bag.take("E E E S S S W W N N P F C"),
            bag.take("6p 6p 6p 7p 7p 7p 8p 8p 8p 9p 9p 1s 2s"),
            bag.take("N N P P F F C C 3s 4s 5s 6s 7s"),
        ]
        draw = bag.take("9s")[0]
        game = Game(wall=deal_wall([dealer, *others], draw, bag))
        game.live.clear()
        tile = next(item for item in game.players[0].hand if item.name() == "9s")
        game.act(0, Discard(tile.uid, False))
        _pass_window(game)
        self.assertEqual(game.result.nagashi, [True, False, False, False])
        self.assertEqual(game.scores, [37000, 21000, 21000, 21000])
        self.assertEqual(sum(game.scores), 100000)

    def test_honba_and_sticks_go_to_nearest_ron(self):
        bag = Bag()
        dealer = bag.take("1m 1m 1m 9m 9m 9m S S S W W W N")
        south = bag.take("3m 4m 4m 5m 6m 6m 7m 8m 2p 3p 4p 5s 5s")
        west = bag.take("2m 3p 3p 4p 4p 5p 5p 6p 6p 7p 7p 9p 9p")
        north = bag.take("1s 1s 4s 4s 6s 6s 7s 7s 8s 8s 9s 9s E")
        draw = bag.take("2m")[0]
        hands = [dealer, south, west, north]
        game = Game(scores=[25000, 25000, 25000, 23000], wall=deal_wall(hands, draw, bag), sticks=2, honba=1)
        tile = next(item for item in game.players[0].hand if item.name() == "2m")
        game.act(0, Discard(tile.uid))
        self.assertIn(Ron(), game.legal_actions(1))
        game.act(1, Ron())
        self.assertIn(Ron(), game.legal_actions(2))
        game.act(2, Ron())
        self.assertEqual(game.sticks, 0)
        self.assertEqual(game.result.wins[0].winner, 1)
        self.assertEqual(game.result.wins[1].winner, 2)
        self.assertEqual(game.scores[1] - 25000, 2000 + 300 + 2000)
        self.assertEqual(game.scores[2] - 25000, 1600)
        self.assertEqual(game.scores[0], 25000 - 2300 - 1600)
        self.assertEqual(game.scores[3], 23000)
        self.assertEqual(sum(game.scores) + 1000 * game.sticks, 100000)

    def test_random_hands_conserve_points(self):
        for seed in range(12):
            rng = random.Random(seed)
            match = Match(rng, mode="hanchan")
            match.play(random_policy(rng, 0.8), limit=20)
            self.assertEqual(sum(match.scores) + 1000 * match.sticks, 100000)
            self.assertTrue(match.hands)


class MatchTests(unittest.TestCase):
    def _finish(self, match: Match, kind: str, winners: list[int]) -> None:
        game = Game(scores=match.scores, sticks=match.sticks, kyoku=match.kyoku, honba=match.honba, dealer=match.dealer)
        wins = [WinRecord(winner, None, None, 0) for winner in winners]
        game.result = HandResult(kind, kind, wins, [False] * 4, [False] * 4)
        game.finished = True
        match.hands.append(game.result)
        match._advance(game)

    def test_table_points_use_25000_and_uma(self):
        match = Match()
        match.scores[:] = [30000, 25000, 25000, 20000]
        self.assertEqual(match.table_points(), [20, 5, -5, -20])

    def test_agariyame_tobi_and_south_entry(self):
        match = Match()
        match.kyoku = 7
        match.scores[:] = [30000, 25000, 25000, 20000]
        self._finish(match, "win", [0])
        self.assertEqual(match.end_reason, "亲家止局")

        match = Match(mode="tonpuu")
        match.kyoku = 3
        match.scores[:] = [20000, 25000, 25000, 30000]
        self._finish(match, "win", [1])
        self.assertEqual(match.end_reason, "东风战结束")

        match = Match(mode="tonpuu")
        match.kyoku = 3
        self._finish(match, "win", [1])
        self.assertFalse(match.finished)
        self.assertEqual(match.kyoku, 4)
        self.assertEqual(match.dealer, 1)
        self.assertEqual(match.honba, 0)

        match = Match()
        match.kyoku = 8
        match.scores[:] = [30000, 25000, 25000, 20000]
        self._finish(match, "draw", [])
        self.assertEqual(match.end_reason, "加时有人达到 30000")

        match = Match()
        match.sticks = 1
        match.scores[:] = [40000, -100, 30000, 29100]
        self._finish(match, "win", [0])
        self.assertEqual(match.end_reason, "击飞")
        self.assertEqual(match.sticks, 0)
        self.assertEqual(match.scores[0], 41000)


if __name__ == "__main__":
    unittest.main()
