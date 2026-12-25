# 立直后攻防的实现与复现

完整半庄是运行和评价单位。每个小局第一家对手立直成立后，本家还未立直且有多个合法弃牌时，实验策略才参与。搜索最远估计到当前小局结束，通过顺位模型考虑之后还会打的局。

## 从一次决策读起

从 [PlanningDiscard.plan](../decision/planning.py) 开始。输入是 [TurnView](../decision/state.py)，包含单家的可见信息和引擎给出的合法弃牌。输出包括候选动作、按座位估计的荣和风险、机会分支、动作效用和所用深度。然后按需要进入相应模块。

| 要理解或修改的部分 | 入口 | 产出及用途 |
| --- | --- | --- |
| 规则、观测和接管边界 | [simulator](../simulator/) 与 [PostRiichi](../decision/agent.py) | 完整半庄、合法动作和本家可见状态。实战裁决都由 RiichiEnv 完成 |
| 训练样本 | [defense.py](../replay/defense.py)、[settlement.py](../replay/settlement.py) | 听牌和候选荣和标签、四家实际结算、下一局场况和最终顺位。绝不把暗手作为在线输入 |
| 对手推断 | [threat.py](../decision/threat.py) | 三家分别估计听牌概率和条件荣和概率。立直家听牌概率固定为 1，自家牌河造成的确定振听直接为 0 |
| 进攻与后续事件 | [events.py](../decision/events.py)、[state.py](../decision/state.py) | 根据弃牌后的向听、进张、牌山余量和立直情形估计小局走向。记录支付方、收款方、庄位、本场和供托 |
| 半庄价值 | [hanchan.py](../decision/hanchan.py) | 四分类逻辑回归估计最终第 1 至第 4 名概率，按 `U(r) = 2.5 - r` 取期望。假想结算已经结束半庄时使用按规则确定的实际顺位 |
| 搜索 | [planning.py](../decision/planning.py) | 自己的选择节点取最大值，机会节点按概率加权。可切换点数和顺位目标、深度、抽样数、节点数和时间预算 |
| 训练与评价 | [training/fit.py](../training/fit.py)、[evaluation/study.py](../evaluation/study.py) | 模型参数、分区清单、概率指标、配对完整半庄报告及耗时 |
| 反事实动作学习 | [counterfactual.py](../training/counterfactual.py)、[fit_counterfactual.py](../training/fit_counterfactual.py)、[choice.py](../decision/choice.py) | 在同一牌山分叉每个合法弃牌，学习局末事件、净得点和半庄顺位价值，并在线直接选牌或与搜索混合 |
| 决策差异与展示 | [decision_diff.py](../evaluation/decision_diff.py)、[explain.py](../evaluation/explain.py) | 比较同一局面的两种决策目标。HTML 展示可调分差的留出牌谱局面 |

### 机会节点如何估值

1. 对当前所有合法弃牌估计三家立即荣和的概率。按座位构造可能的荣和组合，从经验点数分布取支付额。追立的宣言牌立即被荣和时尚未扣立直棒。
2. 没有立即放铳时，经验表估计本家和牌、其他家自摸或互相放铳、流局等结果。支持当前小局直接结算和「继续到我下一次弃牌」两种时间范围。概率先按条件估计，再乘上存活概率。
3. 深度 1 只比较当前动作，余下小局采用牌谱中相近状态的经验结算。深度 2 在存活分支按未见牌枚数抽样下一次本家摸牌，重新比较主动弃牌。超过预算时沿用上一层已完整比较的排序。
4. 将每个结算分别估值，再取期望。使用顺位目标时不再额外加本局点数。别家互相支付时，哪怕本家一点未失，最终顺位也可能改变。

搜索默认先完整计算所有候选的一层估值，再从高到低计算更深层。顺位效用最大为 +1.5，只有剩余概率质量的上界追不上已有最优解时才跳过该机会分支。这个上界约束针对当前构造的近似搜索树。Top3 人类一致率和队友的弃牌模型未用于硬剪枝。

### 近似和评价边界

- 在线用到的荣和概率表示**有合法荣和机会**。第一版近似有机会就荣和，逐家荣和组合用条件独立近似。其他家的副露、追立和交互通过经验结算体现。多层搜索的假想下一巡只显式更新本家的牌与牌河，未模拟三家的暗手或每个吃碰动作。
- 经验结算基于牌谱实际选择，对未实打动作只能根据相近特征外推。顺位预测学到的是历史玩家的后续价值。训练使用天凤规则，实战在 RiichiEnv 雀魂规则下运行。不能用离线概率损失、人类一致率或某一个可视化局面替代对战结论。
- 全场评价固定相同的立直前策略、对手、种子组和座位。优先看平均最终顺位与按种子块配对的区间。触发小局另外报告和牌率、放铳率、净得点和决策 P95。
- `rank-d1-riichi-only` 只屏蔽未立直家在**当前弃牌上立即荣和**的风险。后续三家事件保持一致，用以隔离对未立直家即时威胁的建模贡献。
- 反事实动作模型不会把人类当时选的牌当作唯一正例。对每个采集局面，`training.counterfactual` 复制 RiichiEnv 的同一隐藏状态，逐一尝试合法弃牌，再让固定的 Greedy/Guarded 后续策略打到局末。标签包括 `outcome`（七类局末事件）、`net`（本局净得点）、`value`（最终顺位效用）和 `short`（是否在本家下一次弃牌前结束）。特征只来自当前本家可见的手牌、牌河、立直、向听、进张、役和打点、局次与分差。
- `training.fit_counterfactual` 按完整半庄种子固定分成训练、验证和留出测试。分类目标在 NumPy 逻辑回归与 `HistGradientBoostingClassifier` 之间按验证集 Log-Loss 选择，连续目标在 Ridge 与 `HistGradientBoostingRegressor` 之间按 RMSE 选择。提升树会导出为普通阈值数组，在线推理不依赖 scikit-learn。`ChoiceModel` 可以加载 `value` 或 `net`，`event_probabilities` 暴露四家局末事件分布。
- `ChoicePostRiichi` 是直接学习型策略。`HybridPostRiichi` 将有限深度顺位搜索分数与动作模型分数在同一候选集内标准化后加权，`hybrid-a25-d2` 表示二层搜索和 0.25 学习权重。它用于检验机器学习是否在规则搜索基础上提供稳定增益，不把离线预测指标直接当作整场胜率。
- HMM、完整 DBN、RL 以及从头实现隐状态牌山模拟没有纳入这一版。模型用 NumPy 逻辑回归与频数估计，Mortal S42 仅用作对手。

## 在 WSL 复现

训练只需要锁定的默认依赖和 `replay` 额外依赖，不用 Torch。已有 WSL 环境时可用 `uv run --locked --no-sync` 保留已安装的可选依赖。需要同时装回放和 Mortal 依赖时，在 WSL 使用 `uv sync --locked --all-extras`。本地默认环境可以读权重、运行引擎和打开 HTML。

```bash
OPENBLAS_NUM_THREADS=3 uv run --locked --no-sync python -m training.fit \
  --train 1200 --val 240 --test 240 --shards 6 --workers 8 \
  --model data/models/post-riichi-v1.json.gz --report data/results/fit-v1.json

OPENBLAS_NUM_THREADS=1 uv run --locked --no-sync python -m evaluation.study \
  --model data/models/post-riichi-v1.json.gz --output data/results/study-v1.json \
  --start 29100 --seeds 128 --workers 8 \
  --policies greedy points-d1 rank-d1 points-d2 rank-d2

uv run --locked --no-sync python -m evaluation.decision_diff \
  --model data/models/post-riichi-v1.json.gz --output data/results/objective-diff.json --games 64

uv run --locked --no-sync python -m evaluation.explain \
  --model data/models/post-riichi-v1.json.gz --output data/results/decision.html

uv run --locked --no-sync python -m evaluation.mortal_duel \
  --policy decision.planning:learned_post_riichi --checkpoint data/models/post-riichi-v1.json.gz \
  --device cuda --games 8 --start 37480 --output data/results/mortal-rank-d1.json

# 反事实动作数据和模型（需要 scikit-learn 训练额外依赖）
OPENBLAS_NUM_THREADS=1 uv run --locked --extra learn --no-sync python -m training.counterfactual \
  --model data/models/post-riichi-v1.json.gz --output data/rollout-choice.npz \
  --start 100000 --games 6000 --sample 0.16 --workers 14

uv run --locked --extra learn --no-sync python -m training.fit_counterfactual \
  --input data/rollout-choice.npz --model data/models/choice-v1.json.gz \
  --report data/results/fit-choice-v1.json

OPENBLAS_NUM_THREADS=1 uv run --locked --no-sync python -m evaluation.study \
  --model data/models/post-riichi-v1.json.gz --choice-model data/models/choice-v1.json.gz \
  --choice-target value --output data/results/study-choice-v1.json \
  --start 125000 --seeds 256 --workers 8 \
  --policies greedy choice rank-d2 hybrid-a25-d2
```

训练、决策比较和演示可用 `--parquet` 指定本地凤凰卓 Parquet。`--shards` 在均匀分布的分片中取样，仍按整场牌谱固定划分训练、验证和测试。输出文件默认要求是新路径，所有权重、报告、分片和演示生成文件放在忽略的 `data/` 下。

Mortal 对战传入 `--policy-options '{"depth":2}'` 可以启用二层搜索。日常分析优先用 Greedy 对战，以便扩大样本并做同种子配对。
