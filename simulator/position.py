"""定义策略在一次行动时能看到的局面和能选择的动作。

Position.from_observation 只保留本家手牌、公开信息和合法动作。
牌山只提供剩余张数，对手手牌列表为空。实战和回放都用 Discard(uid, riichi)
表示打哪张牌及是否立直，其他动作沿用 RiichiEnv 的 Action。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from riichienv import Action, ActionType, Meld, Observation, check_riichi_candidates

from simulator.rules.tiles import Tile

from .history import NO_HISTORY, PublicHistory


@dataclass(frozen=True, slots=True)
class Discard:
    """保留研究模型的联合动作编码。uid 为 136 张牌中的实体编号。"""

    uid: int
    riichi: bool = False


Choice = Discard | Action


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

    @classmethod
    def from_observation(cls, obs: Observation, live_count: int, actions: list[Choice],
                         history: PublicHistory = NO_HISTORY) -> Position:
        hands = [Player() for _ in range(4)]
        hands[obs.player_id].hand = [Tile(t) for t in obs.hand]
        called = {m.called_tile for groups in obs.melds for m in groups if m.opened}
        for seat, who in enumerate(hands):
            who.riichi = obs.riichi_declared[seat]
            tedashi = obs.last_tedashis[seat]
            who.last_tedashi = None if tedashi is None else Tile(tedashi)
            who.river = [
                River(Tile(t), t == obs.riichi_sutehais[seat], t in called)
                for t in obs.discards[seat]
            ]
            who.melds = [
                Group(str(m.meld_type).split(".")[-1].lower(), [Tile(t) for t in m.tiles], m)
                for m in obs.melds[seat]
            ]
        responding = any(isinstance(a, Action) and a.action_type == ActionType.PASS for a in actions)
        return cls(
            obs.player_id, hands, obs.scores, obs.oya, 4 * obs.round_wind + obs.kyoku_index,
            obs.honba, obs.riichi_sticks, [Tile(t) for t in obs.dora_indicators],
            live_count, actions, obs.drawn_tile,
            Tile(obs.last_discard) if responding and obs.last_discard is not None else None,
            history,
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
