"""用 Mortal 打出的牌给两层网络一个初始权重。

四个座位共用一个学生。对局仍按 Mortal 打，学生只把 Mortal 的弃牌排到其他合法弃牌前面。
权重写到 student_init.pt，不读 Mortal 的参数文件，也不写 linear_weights.json。
"""

from __future__ import annotations

import random
import time
from pathlib import Path

from .agent import JudgmentNet, play_hand
from .game import Game
from .teacher import MortalTeacher

TRAIN_HANDS = 24
EVAL_HANDS = 8
TRAIN_SEED = 20261130
EVAL_SEED = 20261208
OUT = Path(__file__).with_name("student_init.pt")


def _hands(student: JudgmentNet, teacher: MortalTeacher, hands: int, seed: int, tally: list[int] | None) -> None:
    for index in range(hands):
        game = Game(
            kyoku=index % 8,
            honba=0,
            dealer=index % 4,
            rng=random.Random(seed + index),
        )
        play_hand(game, [student, student, student, student], teacher=teacher, tally=tally)
        kept = sum(game.scores) + 1000 * game.sticks
        print(f"{index + 1}/{hands} 点数合计 {kept}", flush=True)
        if kept != 100000:
            raise RuntimeError(f"点数不守恒: {kept}")


def main() -> None:
    started = time.perf_counter()
    teacher = MortalTeacher(device="cuda")
    student = JudgmentNet(learning=True, seed=0)
    _hands(student, teacher, TRAIN_HANDS, TRAIN_SEED, None)
    student.learning = False
    student.save(OUT)
    tally = [0, 0, 0]
    _hands(student, teacher, EVAL_HANDS, EVAL_SEED, tally)
    elapsed = time.perf_counter() - started
    exact, same_uid, total = tally
    print(f"训练 {TRAIN_HANDS} 局 评估 {EVAL_HANDS} 局 用时 {elapsed:.0f} 秒", flush=True)
    print(f"评估弃牌 {total} 完全一致 {exact} 同一张牌 {same_uid}", flush=True)
    print(f"权重 {OUT}", flush=True)


if __name__ == "__main__":
    main()
