"""定义策略在一次行动时能看到的局面和能选择的动作。

Position.from_observation 只保留本家手牌、公开信息和合法动作。
牌山只提供剩余张数，对手手牌列表为空。实战和回放都用 Discard(uid, riichi)
表示打哪张牌及是否立直，其他动作沿用 RiichiEnv 的 Action。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from riichienv import Action, ActionType, Meld, Observation, check_riichi_candidates
from riichienv.convert import mjai_to_tid

from simulator.rules.tiles import Tile

from .history import NO_HISTORY, PublicHistory


@dataclass(frozen=True, slots=True)
class Discard:
    """保留研究模型的联合动作编码。uid 为 136 张牌中的实体编号。"""

    uid: int
    riichi: bool = False


Choice = Discard | Action


def choice_map_from_observation(env, obs: Observation) -> dict[Choice, Action]:
    """把 RiichiEnv 的原生动作转换成 Position 使用的联合动作集合。

    立直在环境中是两步动作。研究策略收到的仍然是一个
    ``Discard(uid, riichi=True)``，Match 会在提交时拆成宣言和弃牌。其余
    原生动作保留对象本身，因此吃、碰、杠、和牌与跳过都能由策略直接返回。
    """
    options: dict[Choice, Action] = {}
    calls = set()
    for action in sorted(obs.legal_actions(), key=lambda item: (int(item.action_type),
                                                                 item.tile,
                                                                 item.consume_tiles)):
        if action.action_type == ActionType.RIICHI:
            follow = env.clone().step({obs.player_id: action})[obs.player_id]
            for discard in sorted(follow.legal_actions(), key=lambda item: (int(item.action_type),
                                                                             item.tile,
                                                                             item.consume_tiles)):
                if discard.action_type == ActionType.DISCARD:
                    options[Discard(discard.tile, True)] = action
        elif action.action_type == ActionType.DISCARD:
            options[Discard(action.tile)] = action
        elif action.to_mjai() not in calls:
            calls.add(action.to_mjai())
            options[action] = action
    return options


def choices_from_observation(env, obs: Observation) -> list[Choice]:
    return list(choice_map_from_observation(env, obs))


@dataclass
class River:
    tile: Tile
    riichi: bool = False
    called: bool = False


@dataclass
class Group:
    kind: str
    tiles: list[Tile]
    native: Meld


@dataclass
class Player:
    hand: list[Tile] = field(default_factory=list)
    river: list[River] = field(default_factory=list)
    melds: list[Group] = field(default_factory=list)
    riichi: bool = False
    last_tedashi: Tile | None = None


@dataclass
class Position:
    player: int
    players: list[Player]
    scores: list[int]
    dealer: int
    kyoku: int
    honba: int
    sticks: int
    indicators: list[Tile]
    live_count: int
    actions: list[Choice]
    draw: int | None = None
    pending_tile: Tile | None = None
    history: PublicHistory = NO_HISTORY
    pending_actor: int | None = None

    @classmethod
    def from_observation(cls, obs: Observation, live_count: int, actions: list[Choice],
                         history: PublicHistory = NO_HISTORY) -> Position:
        hands = [Player() for _ in range(4)]
        hands[obs.player_id].hand = [Tile(t) for t in obs.hand]
        called = {m.called_tile for groups in obs.melds for m in groups if m.opened}
        for seat, who in enumerate(hands):
            who.riichi = obs.riichi_declared[seat]
            tedashi = obs.last_tedashis[seat]
            tracked = history.river_lengths[seat] == len(obs.discards[seat])
            tedashi_index = history.last_tedashi_index[seat]
            if tracked and tedashi_index >= 0:
                tedashi = obs.discards[seat][tedashi_index]
            who.last_tedashi = None if tedashi is None else Tile(tedashi)
            who.river = [
                River(Tile(t),
                      i == history.declarations[seat] if tracked else t == obs.riichi_sutehais[seat],
                      i in history.called_discards[seat] if tracked else t in called)
                for i, t in enumerate(obs.discards[seat])
            ]
            who.melds = [
                Group(str(m.meld_type).split(".")[-1].lower(), [Tile(t) for t in m.tiles], m)
                for m in obs.melds[seat]
            ]
        responding = any(isinstance(a, Action) and a.action_type == ActionType.PASS for a in actions)
        pending_actor = None
        pending_tile = None
        if responding:
            if history.kan_tile is not None:
                pending_actor, pending_tile = history.kan_actor, Tile(history.kan_tile)
            elif history.pending_discard is not None:
                pending_actor, uid = history.pending_discard
                pending_tile = Tile(obs.last_discard if obs.last_discard is not None else uid)
            else:
                # 部分调用者直接从观测构造 Position，未传入完整公开历史。
                if obs.last_discard is not None:
                    pending_tile = Tile(obs.last_discard)
                for event in reversed(obs.events):
                    parsed = event if isinstance(event, dict) else json.loads(event)
                    if parsed["type"] in ("dahai", "kakan", "ankan"):
                        pending_actor = parsed["actor"]
                        if parsed["type"] != "dahai":
                            pending_tile = Tile(mjai_to_tid(parsed.get("pai") or parsed["consumed"][0]))
                        break
            if pending_actor is None or pending_tile is None:
                ron = next((action for action in actions
                            if isinstance(action, Action) and action.action_type == ActionType.RON), None)
                if ron is not None and ron.tile is not None:
                    pending_actor, pending_tile = ron.target, Tile(ron.tile)
        return cls(
            obs.player_id, hands, obs.scores, obs.oya, 4 * obs.round_wind + obs.kyoku_index,
            obs.honba, obs.riichi_sticks, [Tile(t) for t in obs.dora_indicators],
            live_count, actions, obs.drawn_tile, pending_tile,
            history, pending_actor,
        )

    @property
    def discards(self) -> list[Discard]:
        return [a for a in self.actions if isinstance(a, Discard)]

    def visible_counts(self, hand: list[Tile] | None = None) -> list[int]:
        """吃碰杠的来源牌在牌河和副露中各出现一次。MJAI 同种牌也可能共用编号。"""
        counts = [0] * 34
        if hand is None:
            hand = self.players[self.player].hand
        for tile in hand:
            counts[tile.kind] += 1
        for tile in self.indicators:
            counts[tile.kind] += 1
        for who in self.players:
            for item in who.river:
                counts[item.tile.kind] += 1
            for group in who.melds:
                for tile in group.tiles:
                    counts[tile.kind] += 1
                if group.native.opened:
                    called = group.native.called_tile
                    counts[called // 4 if called is not None else group.tiles[0].kind] -= 1
        return counts


def replay_discards(obs: Observation) -> list[Discard]:
    """牌谱回放只需要弃牌候选。MJAI 不区分同种普通牌的实体编号。"""
    legal = obs.legal_actions()
    reach = set()
    if any(a.action_type == ActionType.RIICHI for a in legal):
        reach = set(check_riichi_candidates(obs.hand))
    return list(dict.fromkeys(
        Discard(a.tile, declare)
        for a in legal if a.action_type == ActionType.DISCARD
        for declare in ((False, True) if a.tile in reach else (False,))
    ))
