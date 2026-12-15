"""在研究用 34 维计数和 RiichiEnv 的实体牌编号之间转换。"""

from functools import lru_cache

from riichienv import calculate_shanten


def shanten(counts) -> int:
    return _distance(tuple(counts))


@lru_cache(maxsize=100000)
def _distance(counts: tuple[int, ...]) -> int:
    return calculate_shanten([4 * k + i for k, n in enumerate(counts) for i in range(n)])
