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

## 牌谱和模型

天凤 XML 经 `simulator/tenhou.py` 转为 MJAI，按天凤规则回放。对手暗手仅用于生成离线监督标签。Top3 在回放和实战共用 448 维候选特征，旧权重可加载。新实验如有旧版特征缓存，应单独重新生成，以免混用不同的向听和合法动作计算结果。

`simulator/reading.py` 保留分牌型的向听和拆解分析，`simulator/hand.py` 用于区分多种听牌形。实际和牌与点数判定由 RiichiEnv 负责。

普通对局、牌桌和测试无需 Mortal。运行可选的对战实验需要另行准备 [Mortal S42 的推理环境和真实权重](teacher/Mortal-S42/INFERENCE.zh-CN.md)。其自带的 libriichi 供老师模型编码观测使用。
