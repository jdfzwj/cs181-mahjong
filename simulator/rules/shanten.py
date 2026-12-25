"""从 34 种牌的枚数计算向听数，供进张枚举和摸牌前瞻反复调用。

shanten(counts) 将计数还原为 RiichiEnv 接受的实体牌编号，按计数缓存结果。
返回 0 表示听牌，-1 表示手牌已构成和牌形。
"""

from functools import lru_cache

from riichienv import calculate_shanten


def shanten(counts) -> int:
    return _distance(tuple(counts))


@lru_cache(maxsize=100000)
def _distance(counts: tuple[int, ...]) -> int:
    return calculate_shanten([4 * k + i for k, n in enumerate(counts) for i in range(n)])
