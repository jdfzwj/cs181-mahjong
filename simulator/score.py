"""点数。

雀魂四人段位场不切上满贯：30 符 4 番、60 符 3 番都不是满贯。
子家荣和这两种牌是 7700，亲家荣和 11600，亲家自摸每家 3900，子家自摸 2000/3900。
役满基本点 8000，双倍 16000，按倍数相加。
"""

from __future__ import annotations


def basic_points(han: int, fu: int, yakuman: int = 0) -> int:
    if yakuman:
        return 8000 * yakuman
    if han >= 13:
        return 8000
    if han >= 11:
        return 6000
    if han >= 8:
        return 4000
    if han >= 6:
        return 3000
    if han >= 5 or (han == 4 and fu >= 40) or (han == 3 and fu >= 70):
        return 2000
    return fu * (2 ** (2 + han))


def ceil100(value: int) -> int:
    return ((value + 99) // 100) * 100


def ron_points(han: int, fu: int, yakuman: int, winner_is_dealer: bool) -> int:
    base = basic_points(han, fu, yakuman)
    return ceil100(base * (6 if winner_is_dealer else 4))


def tsumo_points(han: int, fu: int, yakuman: int, winner_is_dealer: bool) -> tuple[int, int]:
    """返回 (亲家付, 子家付)。和牌者是亲家时，两数相同，三家都付这个数。"""
    base = basic_points(han, fu, yakuman)
    if winner_is_dealer:
        each = ceil100(base * 2)
        return each, each
    return ceil100(base * 2), ceil100(base)


def split_half(total: int) -> tuple[int, int]:
    """折半。不能被 200 整除时，放铳者多付 100。返回 (放铳者, 包牌者)。"""
    hundreds = total // 100
    pao = (hundreds // 2) * 100
    discarder = total - pao
    return discarder, pao
