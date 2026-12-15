# CS181 · 四人立直麻将决策

项目运行完整半庄，当前研究重点是单局中有人立直后的攻防选择及其对最终顺位的影响。研究范围和评价指标见 [AGENTS.md](AGENTS.md)。

## WSL 环境

项目使用 Python 3.12 及以上版本，依赖由 `uv.lock` 固定。建议在 WSL 仓库根目录执行以下命令。

```bash
uv sync --locked
uv run --locked python -m evaluation.hocche
uv run --locked python -m ui.server
```

最后一条命令启动[本地牌桌](http://127.0.0.1:8765)。玩家坐 0 号位，另外三家默认使用 Greedy。每局结算后点击「下一局」继续。

## 从哪里开始

先看 [Position](simulator/position.py) 中本家可以看到什么，再读 [PostRiichi.choose](decision/agent.py)。它在完整半庄中逐次检查对手是否立直。本家尚未立直且有多个弃牌选择时，才让立直后策略接手。其余弃牌沿用 Greedy，和牌、吃碰杠和跳过则由 [DiscardPolicy.react](decision/baseline.py) 统一处理。

| 想研究的问题 | 优先阅读或修改 |
| --- | --- |
| 每个候选弃牌会留下什么手牌、多少向听和进张？ | [state.py](decision/state.py) 的 `TurnView.describe` |
| 如何由牌河和立直更新对手的听牌概率？ | [belief.py](decision/belief.py) 的 `infer_beliefs` |
| 哪张牌可能放铳，预计损失多少点？ | [risk.py](decision/risk.py) 的 `RiskModel.estimate` |
| 打出后继续进攻的期望收益是多少？ | [search.py](decision/search.py) 的 `attack_value` |
| 怎样结合进攻收益和风险给候选排序？ | [utility.py](decision/utility.py) 的 `ActionEvaluator.value` |
| 怎样替换立直后的策略，保持其他阶段一致？ | [agent.py](decision/agent.py) 的 `PostRiichi(strategy=...)` |

当前实现中，`PostRiichi()` 默认在触发后调用已有的 `Expectimax`。直接使用 `Expectimax()` 则整场都做前瞻。`Greedy` 先比较向听，再比较进张，平局时会优先选择预计放铳损失较小的牌。研究风险模块贡献时要考虑这条平局规则。

当前估值使用局内点数，计算方式为「未放铳概率 × 进攻收益 − 预计放铳损失」。损失已经按放铳概率加权。根据局次和分差估计半庄最终顺位、训练风险预测模型仍是后续研究内容。

## 目录与职责

| 目录 | 职责 |
| --- | --- |
| [simulator/](simulator/) | 对接 RiichiEnv，构造单家观测和合法动作，推进牌局并结算 |
| [riichi/](riichi/) | 牌种、拆牌、向听、进张和假设和牌时的计分 |
| [decision/](decision/) | 立直后策略、公共动作规则、状态、信念、风险、前瞻和动作估值 |
| [models/](models/) | 在线推理与离线训练共用的可见信息编码 |
| [replay/](replay/) | 凤凰卓数据、MJAI 与天凤 XML 回放、离线监督标签 |
| [training/](training/) | 训练产物的公共路径 |
| [evaluation/](evaluation/) | 何切题、通用半庄对战、统计指标与 Mortal 对战入口 |
| [Mortal/](Mortal/) | 外部对手的 MJAI 适配器及原始发布包 |
| [ui/](ui/) | 本地交互牌桌 |
| [legacy/](legacy/) | 早期 LinearQ、Imitate、Top3 实验及暂未使用的拆牌分析 |
| [data/](data/) | 本地牌谱、缓存、权重和评价结果，按需生成 |

模拟器通过 `Policy.react(position)` 调用四家策略。策略看到的 `Position` 只包含本家手牌、公开信息和合法动作。模拟器无需导入具体策略，贪心、搜索和牌桌也无需加载 Torch。牌谱回放与实战共同使用 [EncodedTurn](models/encoding.py)，对手暗手只传给 [离线标签生成器](replay/labels.py)。

## 运行完整半庄

```python
from decision import Greedy, PostRiichi
from simulator import Match

match = Match(seed=44)
match.play([PostRiichi(), Greedy(), Greedy(), Greedy()])
print(len(match.hands), match.scores, match.env.ranks())
```

**跟一次具体决策**　在 [PostRiichi.choose](decision/agent.py) 的 `return self.strategy.choose(view)` 处设断点。用上面的种子运行，首次停在东一局一本场，座位 3 已立直，本家是座位 0。用 `self.baseline.choose(view)` 和 `self.strategy.choose(view)` 对比选择。此时 Greedy 打七索，维持四向听，前瞻策略打南，退到五向听。进入 [ActionEvaluator.value](decision/utility.py) 查看 `risk.loss`，两张牌的预计放铳损失分别约为 98 点和 8 点。这是启发式模型的估计，不能据此认定打南更优。

- `Match` 默认运行有赤四人半庄，使用 RiichiEnv 0.4.12 的 `GameRule.default_mjsoul()`。东风战和单局分别用 `mode="tonpuu"`、`mode="single"`。每个座位的顺位从 1 开始。项目另保留 `table_points()` 的 25,000 点基准和 +15、+5、−5、−15 马点，便于对照历史实验。
- `match.play_hand(agents)` 只推进到本局结算。RiichiEnv 处理发牌、合法动作、鸣牌优先级、计分、连庄和终局。
- 自定义策略可以实现 `react(position)`，从 `position.actions` 中返回一个动作。只研究弃牌时，继承 `decision.DiscardPolicy` 并实现 `choose(view)`，由基类统一处理和牌、鸣牌与跳过。可选的 `on_hand_end(seat, score)` 在每局结束后接收本家座位和结算点数，供线性 Q 更新最后一步。
- 手动推进时，先读取 `match.positions`，再将所有当前行动者的选择一次交给 `match.step({座位: 动作, ...})`。立直候选用 `Discard(uid, riichi=True)` 表示，适配层负责把宣言和指定弃牌分两步提交给引擎。

要比较策略，可以使用 [play_match](evaluation/benchmark.py) 和 [summarize](evaluation/metrics.py)。下例固定牌山种子并轮换受测座位，分别对战三家 Greedy。统计中的 `hero_wins` 是拿到一位的半庄数，`hero_win_rate` 和 `hero_deal_in_rate` 是按小局统计的和牌率和放铳率。

```python
from decision import Greedy, PostRiichi
from evaluation.benchmark import play_match
from evaluation.metrics import summarize
from simulator import Match

for policy in (Greedy, PostRiichi):
    rows = [
        play_match(Match(seed=44), policy(), [Greedy() for _ in range(3)], hero_seat=seat)
        for seat in range(4)
    ]
    print(policy.__name__, summarize(rows))
```

## 与 Mortal S42 对战

[对战入口](evaluation/mortal_duel.py) 让一家受测策略与三家 Mortal 打完整半庄。首次在 WSL 使用时，先获取 Mortal 权重并编译 MJAI 编码器。

```bash
git lfs pull --include="Mortal/Mortal-S42/**"
uv run --locked python Mortal/Mortal-S42/build_runtime.py
```

Mortal 仅作为对战对手。前两条命令使用相同的种子和座位安排。最后一条需要已有的 Imitate 权重。

```bash
uv run --locked python -m evaluation.mortal_duel --policy decision:PostRiichi --games 4 --start 18100 --device cuda
uv run --locked python -m evaluation.mortal_duel --policy decision:Greedy --games 4 --start 18100 --device cuda
uv run --locked python -m evaluation.mortal_duel --policy legacy.imitate.model:Imitate --checkpoint data/checkpoints/imitate.pt --games 1 --device cuda
```

- `--policy 模块:名称` 也可以指向自定义工厂函数。每场调用一次，传了 `--checkpoint` 时工厂接收关键字参数 `checkpoint`（`Path`），返回实现 `react(position)` 的策略。对战入口会转发可选的 `on_hand_end(seat, score)`。
- `--device` 控制 Mortal 推理设备。直接加载的 PyTorch 策略默认在 CPU 上以评估模式运行。自定义工厂可以自行选择设备。
- 每场种子递增，受测座位从 0 到 3 循环。默认只打印逐场结果和汇总。加 `--output data/results/duel.json` 可写入新文件，已有文件不会被覆盖。

已有策略实例可直接传给 Python 接口。下例打一场，返回顺位、点数、和牌与放铳局数、决策耗时等统计。

```python
from decision import PostRiichi
from evaluation.mortal_duel import play
from Mortal.mortal import MortalTeacher

result = play(PostRiichi(), seed=18100, hero_seat=2, teacher=MortalTeacher(device="cuda"))
print(result["hero_rank"], result["hero_score"])
```

## 凤凰卓牌谱

训练入口默认直接读取 [hhim8826/tenhou-houou-mjai](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai/tree/f9a5a0dca2ce4a09d73749582694803c96b04b04)。数据版本固定在 `replay/houou.py`。使用 Hugging Face Hub 和 PyArrow 按分片、分批读取，提前结束时关闭文件，无需预先下载整个数据集。

先在 WSL 仓库根目录检查真实牌谱。以下命令只回放和统计，不训练、不写入权重。

```bash
uv run --locked python -m replay.houou --limit 3 --labels
```

有本地分片时，`--parquet` 可指定单个文件或包含 `*.parquet` 的目录。训练入口也可以通过环境变量 `HOUOU_PARQUET` 使用同一份离线数据。

```bash
uv run --locked python -m replay.houou --parquet data/raw --limit 3
```

- 只读取四人有赤半庄，筛选条件为 `kyoku_first == 0` 和 `aka_flag == true`。一行对应完整一场，`events` 是每行一个 JSON 事件的 MJAI 文本。数据集的 `game_id` 是内容摘要，不能用于下载天凤 XML。
- 数据卡记录了不同转换器对杠宝牌时序的处理差异。同场对局的 `game_id` 可能不同，因此按首局四家手牌、指示牌与分数计算指纹，按分片顺序保留第一次出现的记录。用指纹固定分配到训练、验证、测试三个分区，比例约为 8∶1∶1。各实验再从对应分区按顺序取所需场数。小样本可能集中于同一来源，不能代表所有年份。
- `replay.tenhou.read_mjai(events, labels=True)` 使用天凤规则逐局回放。在弃牌前提取本家观测和合法候选，遇立直则截取宣言前的观测。对手暗手只用于离线监督标签。回放中无法匹配合法弃牌的局会整局丢弃并计入失败数。原有 XML 文件仍可通过 `read_match(xml_text)` 回放。
- 牌谱训练监督弃牌和立直选择。对局中的吃碰杠、和牌与跳过仍由共用策略处理。实战默认使用雀魂规则，天凤牌谱上的动作一致率不能替代完整半庄的顺位评估。

## 数据与权重

项目的路径集中在 [training/paths.py](training/paths.py)，从仓库根目录定位。运行训练时会自动创建输出目录。

| 位置                   | 内容                                               | Git 管理 |
| ---------------------- | -------------------------------------------------- | -------- |
| `data/checkpoints/`    | 训练权重与历史实验文件，包括 `linear_weights.json` | 忽略     |
| `data/cache/houou_v1/` | Top3 特征缓存和批量训练分片                        | 忽略     |
| `data/results/`        | 可选的 Mortal 对战报告                             | 忽略     |
| `data/raw/`            | 可选的本地 Parquet 分片和原始牌谱                  | 忽略     |

新检出可直接使用 Greedy、Expectimax 和 PostRiichi。牌谱模型需要自行训练或复制相应权重。旧版 `simulator/_logs/houou_v1/` 的同版缓存可以移至 `data/cache/houou_v1/`，早期 XML 缓存请分开保存。

## 历史实验

每个实验的策略与训练入口保存在同一个子目录。主线策略无需加载这些模型。以下两个牌谱实验覆盖整场弃牌，共用同一测试分区的前 4 场。训练输出写入 `data/checkpoints/`，再次运行会覆盖同名结果。

| 命令                                         | 训练场数 | 验证场数 | 输出         |
| -------------------------------------------- | -------: | -------: | ------------ |
| `uv run --locked python -m legacy.imitate.train` |      176 |        8 | `imitate.pt` |
| `uv run --locked python -m legacy.top3.train`    |      256 |        8 | `top3.pt`    |

- Top3 使用 448 维候选特征。追加数据或恢复训练需要对应的缓存和权重。历史实验使用的测试集与当前划分不同，成绩不能直接比较。
- `uv run --locked python -m legacy.linear_q.train` 运行以三家 Greedy 为对手的单局线性 Q 对照实验，写入 `linear_q.json`，保留历史的 `linear_weights.json`。

历史策略可通过 `legacy.linear_q.model:LinearQ`、`legacy.imitate.model:Imitate` 和 `legacy.top3.model:Ranker` 导入。LinearQ 默认从零权重开始。早期实验的设计和结果见 [弃牌排序训练日志](docs/训练日志.md)。
