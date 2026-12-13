# CS181 · 四人立直麻将决策

研究目标和评价指标见 [AGENTS.md](AGENTS.md)。项目使用 Python 3.12 及以上版本，依赖由 `uv.lock` 固定。建议在 WSL 仓库根目录执行以下命令。

```bash
uv sync --locked
uv run --locked python -m unittest discover -s simulator -t .
uv run --locked python -m simulator.hocche
uv run --locked python -m ui.server
```

最后一条命令启动[本地牌桌](http://127.0.0.1:8765)。玩家坐 0 号位，另外三家默认使用 Greedy。每局结算后点击「下一局」继续。

## 运行完整半庄

```python
from simulator import Match
from simulator.agent import Expectimax, Greedy

match = Match(seed=42)
match.play([Expectimax(), Greedy(), Greedy(), Greedy()])
print(len(match.hands), match.scores, match.env.ranks())
```

- `Match` 默认运行有赤四人半庄，使用 RiichiEnv 0.4.12 的 `GameRule.default_mjsoul()`。东风战和单局分别用 `mode="tonpuu"`、`mode="single"`。每个座位的顺位从 1 开始。项目另保留 `table_points()` 的 25,000 点基准和 +15、+5、−5、−15 马点，便于对照历史实验。
- `simulator.agent.play_hand(match, agents)` 只推进到本局结算。RiichiEnv 处理发牌、合法动作、鸣牌优先级、计分、连庄和终局。旧的 `Game` 和逐人 `act` 接口已移除。
- 自定义策略可以实现 `react(position)`，从 `position.actions` 中返回一个动作。只研究弃牌时实现 `choose(view)` 即可，其余响应由共用策略处理。策略只接收本家手牌与公开信息，不能读取环境或全知牌谱。
- 手动推进时，先读取 `match.positions`，再将所有当前行动者的选择一次交给 `match.step({座位: 动作, ...})`。立直候选用 `Discard(uid, riichi=True)` 表示，适配层负责把宣言和指定弃牌分两步提交给引擎。

## 凤凰卓牌谱

训练入口默认直接读取 [hhim8826/tenhou-houou-mjai](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai/tree/f9a5a0dca2ce4a09d73749582694803c96b04b04)。数据版本固定在 `simulator/houou.py`。使用 Hugging Face Hub 和 PyArrow 按分片、分批读取，提前结束时关闭文件，无需预先下载整个数据集。

先在 WSL 仓库根目录检查真实牌谱。以下命令只回放和统计，不训练、不写入权重。

```bash
uv run --locked python -m simulator.houou --limit 3 --labels
```

有本地分片时，`--parquet` 可指定单个文件或包含 `*.parquet` 的目录。训练入口也可以通过环境变量 `HOUOU_PARQUET` 使用同一份离线数据。

```bash
uv run --locked python -m simulator.houou --parquet /path/to/data --limit 3
```

- 只读取四人有赤半庄，筛选条件为 `kyoku_first == 0` 和 `aka_flag == true`。一行对应完整一场，`events` 是每行一个 JSON 事件的 MJAI 文本。数据集的 `game_id` 是内容摘要，不能用于下载天凤 XML。
- 数据卡记录了不同转换器对杠宝牌时序的处理差异。同场对局的 `game_id` 可能不同，因此按首局四家手牌、指示牌与分数计算指纹，按分片顺序保留第一次出现的记录。用指纹固定分配到训练、验证、测试三个分区，比例约为 8∶1∶1。各实验再从对应分区按顺序取所需场数。小样本可能集中于同一来源，不能代表所有年份。
- `simulator.tenhou.read_mjai(events, labels=True)` 使用天凤规则逐局回放。在弃牌前提取本家观测和合法候选，遇立直则截取宣言前的观测。对手暗手只用于离线监督标签。回放中无法匹配合法弃牌的局会整局丢弃并计入失败数。原有 XML 文件仍可通过 `read_match(xml_text)` 回放。
- 牌谱训练监督弃牌和立直选择。对局中的吃碰杠、和牌与跳过仍由共用策略处理。实战默认使用雀魂规则，天凤牌谱上的动作一致率不能替代完整半庄的顺位评估。

### 训练入口

以下入口会写入模型文件。正式训练前注意备份需要保留的权重。三者共用同一测试分区的前 4 场。

| 命令 | 训练场数 | 验证场数 | 输出 |
| --- | ---: | ---: | --- |
| `uv run --locked python -m simulator.train_logs` | 24 | — | `student_curve.pt`，从 `student_init.pt` 初始化 |
| `uv run --locked python -m simulator.imitate` | 176 | 8 | `imitate.pt` |
| `uv run --locked python -m simulator.top3_train` | 256 | 8 | `top3.pt` |

Top3 保持 448 维候选特征。新缓存位于 `simulator/_logs/houou_v1/`，与旧 XML 实验隔离。追加数据和恢复训练前先生成新缓存。原有权重可加载，历史测试集和新测试集的结果不能直接比较。

## 其他模块

`simulator/reading.py` 保留分牌型的向听和拆解分析，`simulator/hand.py` 用于区分多种听牌形。实际和牌与点数判定由 RiichiEnv 负责。

普通对局、牌桌和测试无需 Mortal。运行可选的对战实验需要另行准备 [Mortal S42 的推理环境和真实权重](teacher/Mortal-S42/INFERENCE.zh-CN.md)。其自带的 libriichi 供老师模型编码观测使用。
