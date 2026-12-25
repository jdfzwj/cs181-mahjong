# 机器学习决策模块

本项目的在线动作不是把一个黑盒网络直接放进牌局。学习模块分成三个用途，均从完整半庄牌谱或同一牌山的离线分叉中得到参数，在线只接收本家可见状态。

## 学什么

| 目标 | 标签 | 模型 | 在线用途 |
| --- | --- | --- | --- |
| `tenpai` | 其他家是否听牌 | 二分类逻辑回归 | 更新三家信念 |
| `ron` | 某家是否能荣和当前弃牌 | 二分类逻辑回归 | 计算逐家放铳风险 |
| `rank` | 进入下一局后最终第 1 至第 4 名 | 四分类逻辑回归 | 把小局结算转换为半庄价值 |
| `events` | 相近状态下四家如何结算 | 条件频数表 | Expectimax 机会节点 |
| `outcome` | 反事实动作后的七类局末事件 | 逻辑回归或提升树 | 解释和校验候选动作后果 |
| `net` | 反事实动作后本局净得点 | Ridge 或提升树 | 直接动作价值的局部目标 |
| `value` | 反事实动作后最终顺位效用 | Ridge 或提升树 | 直接选牌或搜索混合先验 |

`training.fit.py` 训练前三类风险、顺位和事件模型。`training.counterfactual.py` 在一个真实 RiichiEnv 状态上复制引擎，逐个尝试本家所有合法弃牌。牌山和对手暗手只用于生成标签，写入特征的内容仍然限制为公开观测。这样模型不会只学习“当时人类打了什么”，而能比较未被实际选择的动作。

## 特征和标签的尺度

`decision.hand_features.FEATURES` 是动作级特征。包括牌山余量、局次、庄位、当前分差、向听、有效进张、听牌后的荣和与自摸打点、宝牌、可保留安全牌、逐家风险和立直后通过牌。连续标签 `net` 用千点为单位训练，`value` 使用 `2.5 - 最终顺位`，范围约为 `[-1.5, 1.5]`。`outcome` 的类别顺序固定为

```text
hero_tsumo, hero_ron, hero_deal, other_tsumo, sideways, draw, abort
```

## 模型选择和导出

每个目标只用完整半庄种子分区，避免同一场的相邻局面同时出现在训练和测试中。验证集选择标准如下。

- 分类比较 NumPy 逻辑回归和 `HistGradientBoostingClassifier`，以 Log-Loss 为主、Brier 分数为诊断。
- 连续值比较 Ridge 和 `HistGradientBoostingRegressor`，以 RMSE 为主、MAE 和同一局面内的动作排序为诊断。
- 提升树导出成 `decision.predictors.BoostedTrees` 所需的阈值数组，在线推理只依赖 NumPy。scikit-learn 是训练期可选依赖，见 `pyproject.toml` 的 `learn` extra。

## 在线接入

`ChoiceModel` 加载训练产物并把每个合法弃牌编码成一行特征。`ChoicePostRiichi` 在对手立直后的主动决策点直接选预测 `value` 或 `net` 最高的动作，其他时机仍使用共同基线。`HybridPostRiichi` 同时运行 `PlanningDiscard`，只在搜索价值相差不超过 0.02 的候选中把搜索价值和学习价值标准化后混合。这个安全门避免固定后续策略训练出的动作模型替换掉明显更差的搜索动作。它保留 RiichiEnv 的合法动作、四家结算和有限前瞻，适合与纯 Greedy、纯搜索做配对消融。

可用以下策略名运行对照。

```bash
--policies greedy choice rank-d2 hybrid-a10-d2 hybrid-a25-d2 hybrid-a50-d2
--choice-target value   # 或 net
```

离线 Log-Loss、RMSE 和动作排序只能证明模型学到了可预测信号。最终结论仍以固定种子、轮换座位的完整半庄平均顺位、四位率、立直后放铳率和 P95 决策耗时为准。
