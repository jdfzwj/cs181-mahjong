"""在 RiichiEnv 的实体牌编号、策略使用的牌种和 MJAI 牌名之间转换。

Tile.uid 取值 0 到 135，Tile.kind 用 uid 除以 4 取整，得到 0 到 33 的牌种编号。
counts_of 按牌种计数，赤五与普通五合并。需要区分时读取 Tile.aka。
"""

from dataclasses import dataclass

from riichienv.convert import tid_to_mjai

EAST, NORTH, HAKU = 27, 30, 31
RED = (16, 52, 88)
TERMINALS_HONORS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


@dataclass(frozen=True, slots=True)
class Tile:
    uid: int

    @property
    def kind(self) -> int:
        return self.uid // 4

    @property
    def aka(self) -> bool:
        return self.uid in RED

    def name(self) -> str:
        return self.mjai().replace("r", "*")

    def mjai(self) -> str:
        return tid_to_mjai(self.uid)


def is_terminal_or_honor(kind: int) -> bool:
    return kind in TERMINALS_HONORS


def next_dora(kind: int) -> int:
    if kind < 27:
        return kind - kind % 9 + (kind % 9 + 1) % 9
    if kind <= NORTH:
        return EAST + (kind - EAST + 1) % 4
    return HAKU + (kind - HAKU + 1) % 3


def counts_of(tiles: list[Tile]) -> list[int]:
    counts = [0] * 34
    for tile in tiles:
        counts[tile.kind] += 1
    return counts
