# CS181 · 立直后攻防实验

`dev/ECHO` 用 RiichiEnv 跑四人有赤完整半庄，研究对手立直后本家如何在进攻和防守之间取舍。主指标是平均最终顺位，越低越好。问题定义和课程联系见 [AGENTS.md](AGENTS.md)。

## 当前主线

离线使用完整凤凰卓牌谱。逐家风险模型学习听牌和候选牌能否被荣和，事件模型学习四家结算，顺位模型学习进入下一局后的最终顺位分布。新增的反事实动作模型会在同一隐藏牌局内逐个尝试所有合法弃牌，学习局末事件、本局净得点和最终顺位价值。在线只在对手已立直、本家未立直且存在主动弃牌选择时接管，其余行动各实验组共用 Greedy。牌谱中的对手暗手和牌山只用于离线生成标签，不进入在线特征。模型选择和复现命令见 [机器学习决策模块](docs/learning.md)。

使用 [开发与复现指南](docs/planning.md) 从训练到完整半庄对照和案例演示。核心代码入口是 [PlanningDiscard](decision/planning.py) 与 [ChoiceModel](decision/choice.py)。支持使用相同的概率与结算分支，分别按当局点数、最终顺位或反事实动作价值选牌。[首版实验结果](docs/results.md) 记录了离线概率评价、完整半庄对照和两种目标的动作分歧。Mortal S42 只作对战对手。

## 不带权重的引擎示例

从仓库根目录运行，使用 Python 3.12 和 `uv.lock`。默认环境只需 RiichiEnv 和 NumPy。下面的示例固定牌山，分别让基线、四项先验和前瞻策略对战三家 Greedy，每组轮换四个座位。

```bash
uv sync --locked
uv run --locked python - <<'PY'
from decision import DiscardPrior, Greedy, PostRiichi
from evaluation.benchmark import play_match
from evaluation.metrics import summarize
from simulator import Match

for name, make in [
    ("贪心", Greedy),
    ("先验", lambda: PostRiichi(DiscardPrior())),
    ("前瞻", PostRiichi),
]:
    rows = [
        play_match(Match(seed=44), make(), [Greedy() for _ in range(3)], hero_seat=seat)
        for seat in range(4)
    ]
    report = summarize(rows)
    post = report["post_riichi"]
    print(name, report["hero_mean_rank"], post["hands"], post["decisions"], post["mean_net"])
PY
```

在 [PostRiichi.choose](decision/agent.py) 的 `self.strategy.choose(view)` 处设断点。对手已立直、本家未立直、可选弃牌动作至少两个时才接管。其他弃牌交给 Greedy，和牌、吃碰杠和跳过共用 [DiscardPolicy.react](decision/baseline.py)。同种普通牌的不同副本只算一个选择，赤五和普通五分开，立直和不立直分开。

| 任务 | 入口 |
| --- | --- |
| 看本家能知道什么、引擎如何推进 | [Position](simulator/position.py) 和 [Match](simulator/match.py) |
| 看打出一张牌后的向听和进张 | [TurnView.describe](decision/state.py) 和 [riichi/](riichi/) |
| 调整听牌信念和放铳损失 | [belief.py](decision/belief.py) 和 [risk.py](decision/risk.py) |
| 调整有限前瞻和期望收益 | [search.py](decision/search.py) 和 [utility.py](decision/utility.py) |
| 试新策略 | 继承 `DiscardPolicy`，实现 `choose(view)`，返回 `view.actions` 中的动作，传入 `PostRiichi(strategy)` |
| 修改分组或评价指标 | [slices.py](evaluation/slices.py) 和 [metrics.py](evaluation/metrics.py) |

Greedy 优先降低向听、增加进张，同分时比较放铳损失。这个示例可在无牌谱和无权重的默认环境下运行。`PostRiichi()` 的无参策略仍使用原有的局内点数估值，正式对照通过 `evaluation.study` 显式传入训练好的 `PlanningDiscard`。

## 凤凰卓离线对照

在 WSL 上运行。只读取 [凤凰卓 MJAI](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai/tree/f9a5a0dca2ce4a09d73749582694803c96b04b04) 中的四人有赤半庄。可用 `--parquet data/raw` 或环境变量 `HOUOU_PARQUET` 指定本地分片或目录。

```bash
uv run --locked --extra replay python -m replay.houou --limit 3 --labels
uv run --locked --extra replay python -m evaluation.compare --split val --limit 3
```

[houou.py](replay/houou.py) 按首局配牌、指示牌和点数去重，以指纹固定划分训练、验证、测试集，比例约为 8∶1∶1。每个分区按读取顺序取样。[tenhou.py](replay/tenhou.py) 按天凤规则回放，宣言立直前截取观测，无法匹配合法弃牌时丢弃整局并计数。对手暗手只供可选的 [离线标签](replay/labels.py) 使用。

[compare.py](evaluation/compare.py) 保留 master 的同样本牌谱一致率工具。每次符合条件的弃牌都比较两种排序，报告真实动作进入前一、前二、前三的比例及仅一方命中的次数。该指标只用于分析行为，未加入主线搜索的候选筛选。用 [decision_diff.py](evaluation/decision_diff.py) 分析新版两种目标在同一局面上的动作分歧。

- `DiscardPrior` 沿用四项固定评分。向听乘 −9，进张枚数除以 10 后乘 0.15，至少一家立直家的牌河中有该牌加 4，与摸入牌同种且赤牌标记相同加 2。同分优先不立直。
- `Expectimax` 使用实战排序，已有荣和役时过滤的追立动作在离线也不会命中。候选数少时前三覆盖率容易偏高，应同时看第一名和样本数。

## 实战与统计

[play_match](evaluation/benchmark.py) 接受任意实现 `react(position)` 的策略。实战使用雀魂规则。每场记录最终顺位、分数、和牌与放铳局数、受测策略调用的 P50 和 P95 耗时。用 `summarize(rows)` 汇总多场结果。

- `post_riichi` 按小局计触发率、和牌率、放铳率和从开局至结算的平均净得点。`decisions` 计有效弃牌次数，每局只计一次输赢。未触发时相应均值为 `None`。
- `groups` 按首次有效选择时的局次、顺位、分差、牌山、本家已弃张数、立直家数和最佳可达向听分组。分差相对最高分对手，正负 5,000 点为界。牌山剩余 35 张及以下为后半，同分按起始座次排序。离线分组按每次选择的局况计算。
- 判断策略强度应固定对手、种子和座位安排，比较足够多的完整半庄。牌谱一致率只反映行为相似度。

### Mortal S42 对战

Mortal 只作为对手。首次在 WSL 上准备 Git LFS 权重和 Rust 编码器，已有同版产物可以跳过前两条命令。

```bash
git lfs pull --include="Mortal/Mortal-S42/**"
uv run --locked --extra mortal python Mortal/Mortal-S42/build_runtime.py
uv run --locked --extra mortal python -m evaluation.mortal_duel --policy decision:PostRiichi --games 4 --start 18100 --device cuda
```

[对战入口](evaluation/mortal_duel.py) 每场递增种子、轮换受测座位。`--policy 模块:名称` 支持自定义策略类或工厂，`--checkpoint` 指定权重，`--output data/results/duel.json` 写入新报告。牌谱、权重和报告统一放在已忽略的 `data/` 下。需要在 WSL 同时使用两组依赖时运行 `uv sync --locked --all-extras`。
