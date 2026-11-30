"""雀魂四人段位场用的牌。

136 张：万筒索各 1–9 四张，东南西北白发中各四张。
赤宝牌是五万、五筒、五索各一张。赤五在面子里仍当作普通五。
"""

from __future__ import annotations

from dataclasses import dataclass


MAN, PIN, SOU = 0, 9, 18
EAST, SOUTH, WEST, NORTH = 27, 28, 29, 30
HAKU, HATSU, CHUN = 31, 32, 33
AKA_KINDS = (4, 13, 22)
TERMINALS_HONORS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
WINDS = (EAST, SOUTH, WEST, NORTH)
DRAGONS = (HAKU, HATSU, CHUN)
GREEN = (19, 20, 21, 23, 25, 32)

KIND_CHAR = "mpsz"


@dataclass(frozen=True, slots=True)
class Tile:
    kind: int
    aka: bool
    uid: int

    def name(self) -> str:
        if self.kind >= 27:
            return "ESWNPFC"[self.kind - 27]
        suit = "mps"[self.kind // 9]
        rank = self.kind % 9 + 1
        text = f"{rank}{suit}"
        if self.aka:
            text += "*"
        return text

    def __str__(self) -> str:
        return self.name()

    def mjai(self) -> str:
        if self.kind >= 27:
            return "ESWNPFC"[self.kind - 27]
        suit = "mps"[self.kind // 9]
        rank = self.kind % 9 + 1
        if self.aka:
            return f"5{suit}r"
        return f"{rank}{suit}"


def is_terminal_or_honor(kind: int) -> bool:
    if kind >= 27:
        return True
    rank = kind % 9
    return rank == 0 or rank == 8


def is_simple(kind: int) -> bool:
    return kind < 27 and kind % 9 not in (0, 8)


def next_dora(kind: int) -> int:
    if kind < 27:
        base = kind - kind % 9
        return base + (kind % 9 + 1) % 9
    if kind <= NORTH:
        return EAST + (kind - EAST + 1) % 4
    return HAKU + (kind - HAKU + 1) % 3


def parse_tile(text: str, uid: int) -> Tile:
    text = text.strip()
    aka = text.endswith("*")
    if aka:
        text = text[:-1]
    if text in ("E", "S", "W", "N", "P", "F", "C"):
        return Tile("ESWNPFC".index(text) + 27, False, uid)
    if len(text) != 2 or text[1] not in "mps":
        raise ValueError(f"无法识别的牌: {text}")
    rank = int(text[0])
    if rank < 1 or rank > 9:
        raise ValueError(f"无法识别的牌: {text}")
    kind = "mps".index(text[1]) * 9 + rank - 1
    if aka and kind not in AKA_KINDS:
        raise ValueError(f"只有五可以是赤宝牌: {text}")
    return Tile(kind, aka, uid)


def parse_tiles(spec: str, start_uid: int = 0) -> list[Tile]:
    parts = spec.split()
    return [parse_tile(part, start_uid + i) for i, part in enumerate(parts)]


def counts_of(tiles: list[Tile] | tuple[Tile, ...]) -> list[int]:
    counts = [0] * 34
    for tile in tiles:
        counts[tile.kind] += 1
    return counts


def aka_count(tiles) -> int:
    return sum(1 for tile in tiles if tile.aka)


def build_wall(rng, uid_start: int = 0) -> list[Tile]:
    tiles: list[Tile] = []
    uid = uid_start
    for kind in range(34):
        n_normal = 4
        if kind in AKA_KINDS:
            tiles.append(Tile(kind, True, uid))
            uid += 1
            n_normal = 3
        for _ in range(n_normal):
            tiles.append(Tile(kind, False, uid))
            uid += 1
    if len(tiles) != 136:
        raise RuntimeError(f"牌数是 {len(tiles)}，不是 136")
    rng.shuffle(tiles)
    return tiles
