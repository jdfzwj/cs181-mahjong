"""读取冻结的天凤策略验证集。"""

import gzip
import json
from pathlib import Path

from .houou import GameLog

VERSION = 1


def load_validation(path: Path) -> tuple[dict, list[tuple[GameLog, list[dict]]]]:
    games, seen = [], set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if header["version"] != VERSION:
            raise ValueError("验证集版本不匹配")
        for line in stream:
            record = json.loads(line)
            game = GameLog(**record["game"])
            if not game.policy_validation or game.deal in seen or not record["starts"]:
                raise ValueError(f"验证场次重复、分区错误或缺少接管点 {game.game_id}")
            seen.add(game.deal)
            games.append((game, record["starts"]))
    if len(games) != header["games"] or sum(len(items) for _, items in games) != header["counts"]["scenarios"]:
        raise ValueError("验证集场次或接管点数量不符")
    return header, games
