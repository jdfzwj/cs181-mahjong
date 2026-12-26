# 策略验证 · 固定混合桌

## 固定评估矩阵

使用天凤规则打完整半庄。每小局由四家 Mortal S42 开局。首次轮到未立直的本家面对恰一家已成立立直且仍可主动决策时，本家按受测策略选择 `Position.actions` 中的任意合法动作，三名对手切换为 Mortal、Top3、Greedy 各一家。下一小局四家重新由 Mortal 开局。触发前已出现两家立直或由本家率先立直的小局沿用四家 Mortal。

| 受测本家 | 接管后的三名对手 | 半庄场数 |
|---|---|---:|
| ECHO | Mortal + Top3 + Greedy | 96 |
| Mortal | Mortal + Top3 + Greedy | 96 |
| Top3 | Mortal + Top3 + Greedy | 96 |
| Greedy | Mortal + Top3 + Greedy | 96 |

四组使用同一批 24 个种子（`181908001–181908024`），每个种子轮换本家四席。同一种子和席位下，四种本家策略遇到的对手顺序相同。每个本家席位分别把三名对手的六种相对次序各安排四次。作为对手时，Top3 与 Greedy 也接收完整合法动作。策略验证加载 Top3 原弃牌网络与全动作权重。Greedy 使用向听、有效进张和安全度评价弃牌、鸣牌与跳过。

所有半庄均纳入统计，包括未触发接管的场次。同一种子和席位逐事件检查首次接管前的公开历史。主指标为平均最终顺位，并报告 ECHO 相对三个对照的配对顺位差。95% 区间按种子重抽样，同一种子的四席一起抽取。辅报四位率、平均终局点数、整场与接管小局的和牌率和放铳率、动作类型分布及本家决策延迟 P50/P95。Mortal 的延迟包含会话和批推理等待。

## 历史四阵容对照

历史实验在四种对手阵容下分别比较了四种本家策略，每个组合各打了 96 场。下表的 Rank-D1 是 ECHO 当时的实验名。配对差在同阵容、同种子、同席位及同对手次序内计算，95% 区间按种子重抽样。

### 最终顺位

| 接管后的三名对手 | 本家 Mortal | 本家 Rank-D1 | 本家 Top3 | 本家 Greedy |
|---|---:|---:|---:|---:|
| Mortal × 3 | 2.500 | 2.604 | 2.635 | 2.833 |
| Top3 × 3 | 2.573 | 2.438 | 2.375 | 2.604 |
| Greedy × 3 | 2.208 | 2.302 | 2.510 | 2.635 |
| Mortal + Top3 + Greedy | 2.271 | 2.417 | 2.375 | 2.677 |

下表为 Rank-D1 减同阵容下的对照策略，负数表示 Rank-D1 平均顺位更好。

| 接管后的三名对手 | 相对 Mortal | 相对 Top3 | 相对 Greedy |
|---|---:|---:|---:|
| Mortal × 3 | +0.104 [-0.094, +0.312] | -0.031 [-0.219, +0.146] | -0.229 [-0.510, +0.052] |
| Top3 × 3 | -0.135 [-0.354, +0.062] | +0.062 [-0.167, +0.312] | -0.167 [-0.375, +0.042] |
| Greedy × 3 | +0.094 [-0.073, +0.250] | -0.208 [-0.375, -0.031] | -0.333 [-0.552, -0.115] |
| Mortal + Top3 + Greedy | +0.146 [-0.042, +0.323] | +0.042 [-0.136, +0.208] | -0.260 [-0.448, -0.083] |

- Rank-D1 在四种阵容的平均顺位均优于 Greedy。三家 Greedy 桌和混合桌的配对区间低于零。
- Rank-D1 与 Top3 的结果随阵容变化。对三家 Greedy 时，Rank-D1 改善 0.208 名，区间为 `[-0.375, -0.031]`。另外三组的区间跨零。
- 相对本家全程 Mortal，四种阵容的配对区间均跨零。与三家 Mortal 对战时，Rank-D1 的点估计落后 0.104 名，与首轮独立 Test 的 0.097 名相近。

### Rank-D1 的整场表现与接管成本

和牌率、放铳率以整场小局数为分母。延迟仅计 Rank-D1 选择弃牌或追立的耗时。

| 接管后的三名对手 | 四位率 | 平均终局点数 | 和牌率 | 放铳率 | 接管小局 / 全部小局 | P95 毫秒 |
|---|---:|---:|---:|---:|---:|---:|
| Mortal × 3 | 29.17% | 23,345 | 20.54% | 13.26% | 443/1003 | 6.12 |
| Top3 × 3 | 23.96% | 27,176 | 23.27% | 12.74% | 444/997 | 5.04 |
| Greedy × 3 | 15.62% | 29,525 | 23.62% | 10.25% | 446/995 | 4.66 |
| Mortal + Top3 + Greedy | 19.79% | 26,465 | 21.88% | 11.75% | 435/987 | 4.85 |

Rank-D1 每组接管约 44% 的小局，决策 P95 在 4.66 至 6.12 毫秒之间。四组的整场放铳率均低于 Top3 和 Greedy，这一指标与最终顺位一起衡量攻防取舍。

## 运行入口

在 WSL 通过 `--policy-loader` 传入自训策略加载器。评估进程各加载一次权重，加载器接受 `--checkpoint` 和可选的 `--policy-options`，并返回无参工厂。工厂为每场创建一个实现 `react(position)` 的策略实例。接管时策略收到本家可见局面与完整合法动作。`Discard(uid, riichi=True)` 仍是研究层把立直宣言和宣言牌合并后的联合动作，吃、碰、杠、和牌、流局和跳过保留 RiichiEnv 原生动作。

ECHO 使用一层前瞻，以期望最终顺位为目标。概率节点先处理立即放铳，再预测下次本家决策前的小局结算。局末枚举学习得到的基本点档位，按规则结算四家点数，并对每个可达的下一局预测顺位。尚可继续的分支在截断时使用局中价值。已知本家的和牌牌形用规则计算，隐藏的里宝牌保留为条件支付分布。

在 WSL 抽取完整半庄分区并训练。调参集用于模型选择，留出集用于预测质量报告。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
.venv/bin/python -m training.extract --parquet data/houou-6k --output data/full-action/features --workers 20 --batch 32
.venv/bin/python -m training.fit --input data/full-action/features --output data/full-action/model \
  --top3 data/models/top3-70e11de.pt --top3-action-device cuda
```

固定混合桌通过以下入口运行，单种子冒烟可用 `--seeds 1` 写入单独目录。历史四阵容的逐场结果位于 `data/lineups-r1/`。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  CS181_FOREST=data/forest.so .venv/bin/python -m evaluation.lineups \
  --policy-loader decision.planning:load_echo_factory \
  --checkpoint data/full-action/model/planning.json.gz \
  --top3-actions data/full-action/model/top3-action.json.gz \
  --root data/validation-mixed/full-action
```
