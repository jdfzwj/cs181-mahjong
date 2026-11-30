# S42.8k 推理说明

S42.8k 处理四人日麻半庄。推荐输入 mjai 事件流，让 `libriichi.mjai.Bot` 维护局面、编码观察并转换动作；不要自行拼接 Mortal 观察张量。

## 安装和运行

需要 CPython 3.12、Rust 工具链及本机 C/C++ 链接器。Windows 使用 x64 Python、MSVC Rust 和 Visual Studio C++ Build Tools；macOS 使用 Xcode Command Line Tools；Linux 使用 C/C++ 编译器。包内没有跨平台通用的二进制扩展。

在本目录执行：

```bash
python -m pip install -r requirements.txt
python build_runtime.py
python inference.py --smoke --device cpu
```

`build_runtime.py` 使用包内 Cargo.lock，为当前 Python 构建 `libriichi`。首次构建可能需要下载 Cargo.lock 中的依赖。完整冒烟必须同时通过张量与 mjai 检查；不会把缺少编码器当成成功。

Python 调用：

```python
from inference import load_engine, Session

engine = load_engine('cpu')
session = Session(engine, seat=0)
# Feed each observed mjai event in order.
reaction = session.react(event)
if reaction is not None:
    apply_action(reaction)
```

`event` 是脚手架产生的 mjai 字典，`apply_action` 由脚手架实现。也可运行 `python inference.py --seat 0 --device cpu`：标准输入每行一个事件，标准输出只在需要动作时输出动作 JSON。它不会为每条无动作事件输出占位行。CUDA 用户先安装适合本机的 PyTorch 构建，再选择 `--device cuda`；本发布包尚未做 CUDA 实机验收。

## 观察与动作契约

链路为 `mjai → libriichi Bot → Brain → DQN → 合法 Q argmax → mjai`。Brain 输出 1024 维表示，DQN 输出 46 维 Q。推理不需要 AuxNet、GRP、优化器或其他玩家的隐藏手牌。

| 索引 | 动作 |
|---|---|
| 0–33 | 普通牌打牌：万、筒、索、东南西北白发中 |
| 34–36 | 打红五万、红五筒、红五索 |
| 37 | 立直宣言 |
| 38–40 | 吃：低位、中位、高位 |
| 41 | 碰 |
| 42 | 杠；具体牌及杠类型由编码器的后续流程确定 |
| 43 | 和牌：荣和或自摸 |
| 44 | 九种九牌 |
| 45 | 过 |

若直接调用 `engine.react_batch([obs], [mask], None)`，`obs` 必须为有限的 float32 `(1012,34)`，`mask` 为 bool `(46,)` 且至少有一个合法动作。返回 Q 是 Python 列表；转为 NumPy 数组后才能使用布尔索引。非法动作 Q 为 `-inf`，只要求合法动作 Q 有限。

默认贪心，Boltzmann epsilon 为 0；CUDA 开 AMP，CPU 关闭 AMP；启用和牌规则保护；关闭 quick eval 以保留完整 Q。mjai 动作中的 `meta.q_values` 是按 `mask_bits` 压缩的合法动作值，不是完整 46 维数组，也不是胜率。

## 事件处理

自己的起手与摸牌使用真实牌名，其他玩家隐藏手牌和摸牌用 `?`。牌名为 `1m..9m`、`1p..9p`、`1s..9s`、`E S W N P F C`，红五为 `5mr 5pr 5sr`。

把所有可观察事件按顺序回灌 Bot。立直包含宣言和随后的打牌：必须把已执行的 `reach` 事件回灌后再处理后续反应。杠也需要完整事件处理，不应只执行索引 42 就跳过后续流程。新半庄或换座位时创建新的 Session；局间正常发送 `end_kyoku` 和下一局 `start_kyoku`。

原始 `deploy-v1` 和公开的 `s42-inference.pth` 文件哈希不同，因为后者去除了训练状态和所有原始元数据。公开权重的 652 个推理张量及缓冲区与原检查点逐项相同。确切文件身份见 `model-identity.json`。
