"""从权重 0 训练线性 Q。对手是两层网络。评估用另一批种子。"""

from __future__ import annotations

import json
import random
import time

from decision import LinearQ, TurnView
from decision.models.student import JudgmentNet
from decision.features import DIM, START
from evaluation.hocche import CASES, pose
from simulator import Discard, Match, Position

from .paths import CHECKPOINTS_DIR

EPISODES = 500
TRAIN_SEED = 20261001
EVAL_SEED = 20261128
EVAL_HANDS = 24
OUT = CHECKPOINTS_DIR / "linear_q.json"


def train(episodes: int, teacher, seed: int = 20261001) -> LinearQ:
    """对手和局数由调用者给定。评估时 training 为假，epsilon 为 0。"""
    rng = random.Random(seed)
    learner = LinearQ(training=True, rng=rng)
    for episode in range(episodes):
        learner.epsilon = 0.30 + (0.05 - 0.30) * episode / max(episodes - 1, 1)
        agents = [teacher, teacher, teacher, teacher]
        agents[episode % 4] = learner
        game = Match("single", kyoku=episode % 8, honba=episode % 3, seed=seed + episode)
        game.play_hand(agents)
        if episodes >= 100 and (episode + 1) % 100 == 0:
            print(f"{episode + 1}/{episodes}", flush=True)
    learner.training = False
    learner.epsilon = 0.0
    return learner


def _view(game: Position) -> TurnView:
    actions = game.discards
    return TurnView(game, 0, actions)


def _label(game: Position, action: Discard) -> tuple[str, bool]:
    tile = next(tile for tile in game.players[0].hand if tile.uid == action.uid)
    return tile.name(), action.riichi


def _blocks() -> list[tuple[str, int, int]]:
    ordered = sorted(START.items(), key=lambda item: item[1])
    spans = []
    for index, (name, start) in enumerate(ordered):
        end = ordered[index + 1][1] if index + 1 < len(ordered) else DIM
        spans.append((name, start, end))
    return spans


def _feature_name(index: int) -> str:
    for name, start, end in _blocks():
        if start <= index < end:
            local = index - start
            if name == "mode_discard":
                return f"{('进攻', '平衡', '防守')[local // 34]}弃牌{local % 34}"
            return f"{name}[{local}]"
    return str(index)


def _mean_score(agent, hands: int, seed: int) -> float:
    teacher = JudgmentNet()
    total = 0
    for index in range(hands):
        seat = index % 4
        agents = [teacher, teacher, teacher, teacher]
        agents[seat] = agent
        game = Match("single", kyoku=index % 8, honba=index % 3, seed=seed + index)
        game.play_hand(agents)
        total += game.scores[seat]
    return total / hands


def _agree(agent) -> tuple[int, int]:
    teacher = JudgmentNet()
    same = 0
    for row in CASES:
        game = pose(*row[2:])
        view = _view(game)
        left = _label(game, agent.choose(view))
        right = _label(game, teacher.choose(view))
        same += left == right
    return same, len(CASES)


def main() -> None:
    started = time.perf_counter()
    learner = train(EPISODES, JudgmentNet(), TRAIN_SEED)
    elapsed = time.perf_counter() - started
    weights = {str(index): value for index, value in learner.weights.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(weights), encoding="utf-8")
    blank = LinearQ()
    trained_score = _mean_score(learner, EVAL_HANDS, EVAL_SEED)
    blank_score = _mean_score(blank, EVAL_HANDS, EVAL_SEED)
    trained_agree, total = _agree(learner)
    blank_agree, _ = _agree(blank)
    largest = sorted(learner.weights.items(), key=lambda item: abs(item[1]), reverse=True)[:12]
    print(f"局数 {EPISODES} 用时 {elapsed:.0f} 秒 非零权重 {len(learner.weights)}")
    print(f"评估 {EVAL_HANDS} 局平均点数 训练后 {trained_score:.0f} 权重为 0 {blank_score:.0f}")
    print(f"和读场况的切牌一致 训练后 {trained_agree}/{total} 权重为 0 {blank_agree}/{total}")
    for index, value in largest:
        print(f"{_feature_name(index)} {value:.1f}")


if __name__ == "__main__":
    main()
