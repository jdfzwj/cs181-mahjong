"""用 Mortal 打出的牌给两层网络一个初始权重。

四个座位共用一个学生。对局仍按 Mortal 打，学生只把 Mortal 的弃牌排到其他合法弃牌前面。
权重写到 student_init.pt，不读 Mortal 的参数文件，也不写 linear_weights.json。
"""

from __future__ import annotations

import time

from decision import LinearQ, TurnView
from decision.models.student import JudgmentNet
from simulator import Choice, Discard, Match, Position
from teacher.mortal import MortalTeacher

from .paths import CHECKPOINTS_DIR

TRAIN_HANDS = 24
EVAL_HANDS = 8
TRAIN_SEED = 20261130
EVAL_SEED = 20261208
OUT = CHECKPOINTS_DIR / "student_init.pt"


def imitate_hand(match: Match, agents: list, teacher: MortalTeacher, play_own: bool = False, tally=None):
    """老师按座位接收各自的 MJAI 事件。学生只学习老师选中的弃牌。"""
    if match.finished or len(agents) != 4:
        raise ValueError("需要未结束的对局和四家策略")
    teacher.open()
    while True:
        choices = {}
        for seat, position in match.positions.items():
            shown = teacher.choose(match.observations[seat], position.actions)
            choices[seat] = _imitate(position, agents[seat], shown, play_own, tally)
        result = match.step(choices)
        if match.declaration is not None:
            teacher.observe(match.declaration)
        if result is not None:
            return result


def _imitate(game: Position, agent, shown: Choice, play_own: bool, tally) -> Choice:
    if not isinstance(shown, Discard) or not isinstance(agent, (LinearQ, JudgmentNet)):
        return shown
    view = TurnView(game, game.player, game.discards)
    if isinstance(agent, LinearQ) and agent.training:
        agent.learn(view.features(shown), [view.features(a) for a in view.actions if a != shown])
    elif isinstance(agent, JudgmentNet) and agent.learning:
        agent.learn(view, shown)
    elif play_own or tally is not None:
        picked = agent.choose(view)
        if tally is not None:
            tally[0] += picked == shown
            tally[1] += picked.uid == shown.uid
            tally[2] += 1
        if play_own:
            return picked
    return shown


def _hands(student: JudgmentNet, teacher: MortalTeacher, hands: int, seed: int, tally: list[int] | None) -> None:
    for index in range(hands):
        game = Match("single", kyoku=index % 8, seed=seed + index)
        imitate_hand(game, [student, student, student, student], teacher=teacher, tally=tally)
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
    OUT.parent.mkdir(parents=True, exist_ok=True)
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
