"""根据行动前的局况给实战和牌谱样本分组，便于比较不同条件下的策略表现。

tags(view) 用本家与最高分对手的点差划分领先、胶着和落后，用所有候选弃牌中
最低的向听数表示手牌进度。实战按每局首次有效选择分组，回放按每次选择分组。
"""

from decision import TurnView


def tags(view: TurnView) -> dict[str, str]:
    game, seat = view.game, view.player
    scores = game.scores
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    gap = scores[seat] - max(score for i, score in enumerate(scores) if i != seat)
    threats = sum(who.riichi for i, who in enumerate(game.players) if i != seat)
    best = min(view.describe(a).distance for a in view.actions)
    return {
        "局次": ("东一二", "东三四", "南一二", "南三四", "延长局")[min(game.kyoku // 2, 4)],
        "顺位": f"第{order.index(seat) + 1}",
        "分差": "领先" if gap >= 5000 else "落后" if gap <= -5000 else "胶着",
        "牌山": "后半" if game.live_count <= 35 else "前半",
        "本家已弃": "至少12张" if len(game.players[seat].river) >= 12 else "不足12张",
        "立直对手": f"{threats}家",
        "向听": "听牌" if best <= 0 else "一向听" if best == 1 else "两向听以上",
    }
