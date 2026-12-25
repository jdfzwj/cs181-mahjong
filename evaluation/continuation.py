"""从冻结的同一行动点续打目标小局，按需将后续半庄全部交还 Mortal。"""

from collections import Counter
from dataclasses import asdict
from time import perf_counter_ns

from riichienv import GameRule
from riichienv.convert import tid_to_mjai

from decision import Greedy, TurnView
from decision.guarded import GuardedDiscard
from decision.hanchan import RANK_UTILITY, Table, ranks
from decision.planning import PlanningDiscard, SearchConfig
from simulator import Discard, Match

from .mortal_duel import MortalSeat, TakeoverSeat
from .slices import tags

POLICIES = ("Mortal", "Greedy", "GuardedDiscard", "Points-D1", "Rank-D1", "Rank-D2",
            "Rank-D2-RiichiOnly", "Rank-D2-NoLeaf")


def strategy(name, model):
    if name == "Mortal":
        return None
    if name == "Greedy":
        return Greedy()
    if name == "GuardedDiscard":
        return GuardedDiscard()
    if name not in POLICIES:
        raise ValueError(name)
    config = SearchConfig(depth=2 if "D2" in name else 1, riichi_only=name.endswith("RiichiOnly"),
                          use_leaf=not name.endswith("NoLeaf"))
    return PlanningDiscard(model, config, "points" if name == "Points-D1" else "rank")


def config(name, model):
    planner = strategy(name, model)
    return dict(name=name, **asdict(planner.config), objective=planner.objective) if isinstance(
        planner, PlanningDiscard) else dict(name=name)


def value(table, seat, model):
    return float(model.rank.predict([table.rank_features(seat)])[0] @ RANK_UTILITY)


def finish(match, teacher, seat, seed, walls, cache):
    """以接管后的相对局序配对。两条轨迹可以有不同庄家、局次或连庄次数。"""
    if match.finished:
        return match.env.ranks()[seat], match.scores[seat], 0
    key = Table.from_position(next(iter(match.positions.values())))
    if key in cache:
        return cache[key]
    i = 0
    while not match.finished:
        t = Table.from_position(next(iter(match.positions.values())))
        match = Match(seed=seed + i + 1, scores=list(t.scores), kyoku=t.kyoku, honba=t.honba,
                      sticks=t.sticks, rule=GameRule.default_tenhou())
        # reset 后庄家已摸第一张。比较按相对庄位重排的配牌和余下牌山。
        dealt = [sorted(h) for h in match.env.hands]
        signature = (dealt[t.dealer:] + dealt[:t.dealer], match.env.drawn_tile, match.env.wall)
        if walls.setdefault(i, signature) != signature:
            raise RuntimeError(f"配对牌山不一致 {seed=} {i=}")
        teacher.open()
        match.play_hand([MortalSeat(match, teacher)] * 4)
        i += 1
    cache[key] = match.env.ranks()[seat], match.scores[seat], i
    return cache[key]


def _key(action):
    if isinstance(action, Discard):
        return ("reach" if action.riichi else "dahai", action.uid)
    return ("native", action.to_mjai())


def play_target(scenario, model, teacher, name, reference, full, walls, cache):
    seat = scenario.seat
    match = scenario.match.fork()
    teacher.resume(match.prefix)
    base = MortalSeat(match, teacher)
    agent = strategy(name, model)
    hero = TakeoverSeat(match, teacher, agent) if agent else None
    trace = []
    diverged = False
    times = []
    first = None
    while True:
        choices = {}
        for player, pos in match.positions.items():
            start = perf_counter_ns()
            choice = (hero if hero and player == seat else base).react(pos)
            elapsed = (perf_counter_ns() - start) / 1e6
            if player == seat and isinstance(choice, Discard) and TurnView.from_position(pos).post_riichi_choice:
                if first is None:
                    first = ("立直 " if choice.riichi else "") + tid_to_mjai(choice.uid)
                if hero is None:
                    times.append(elapsed)
            choices[player] = choice
        actions = {p: _key(a) for p, a in choices.items()}
        if reference is not None and not diverged:
            expected = reference[len(trace)]
            if actions != expected:
                if actions.keys() != expected.keys() or any(actions[p] != expected[p] for p in actions if p != seat):
                    raise RuntimeError("策略分歧前出现了不同的对手行动")
                if not hero or not hero.times or seat not in actions:
                    raise RuntimeError("非接管动作导致分歧")
                diverged = True
        trace.append(actions)
        hand = match.step(choices)
        if hand:
            break
    if reference is not None and not diverged and trace != reference:
        raise RuntimeError("无分歧时历史长度不同")
    if hero:
        times = hero.times
    before = scenario.match.positions[seat]
    start_table = Table.from_position(before)
    after = 2.5 - match.env.ranks()[seat] if match.finished else value(
        Table.from_position(next(iter(match.positions.values()))), seat, model)
    wins = [e for e in hand.events if e["type"] == "hora"]
    row = dict(net=hand.scores[seat] - before.scores[seat], estimated=after - value(start_table, seat, model),
               win=any(e["actor"] == seat for e in wins),
               deal_in=any(e["target"] == seat != e["actor"] for e in wins),
               ms=times, first=first, diverged=diverged,
               depths=dict(Counter(hero.depths)) if hero else {},
               multi=sum(n > 1 for n in hero.threats) if hero else 0)
    if full:
        rank, score, n = finish(match, teacher, seat, scenario.seed, walls, cache)
        row.update(rank=rank, score=score, fourth=rank == 4, future_hands=n)
    return row, trace


def compare(scenario, names, model, teacher, full):
    pos = scenario.match.positions[scenario.seat]
    group = tags(TurnView.from_position(pos))
    group["局号"] = str(pos.kyoku)
    group["当前顺位"] = str(ranks(pos.scores)[scenario.seat])
    rows = {}
    reference = None
    walls, cache = {}, {}
    for name in names:
        rows[name], trace = play_target(scenario, model, teacher, name, reference, full, walls, cache)
        if reference is None:
            reference = trace
    return dict(**scenario.descriptor(), groups=group, policies=rows, walls=len(walls))
