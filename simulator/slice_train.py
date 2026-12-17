"""对多种切开条件各做一次专训对照。

从 top3.pt 接着微调，只看该段验证集前三名能不能超过全体模型。
不改 top3.pt。超过时才写入 simulator/_logs/slices/。
已完成的切开会跳过，可接着跑。
"""

from __future__ import annotations

import gc
import random
import time
from pathlib import Path

import torch

from .slice_probe import _hits, _tags
from .top3_data import FEAT
from .top3_train import CACHE, Ranker, _bulk_dir, _epoch

BIG = Path(__file__).with_name("top3.pt")
OUT_DIR = Path(__file__).with_name("_logs") / "slices"
SUMMARY = OUT_DIR / "summary.txt"
LOG = Path(__file__).with_name("_logs") / "slice_train.txt"

AXES = (
    ("牌山", "后半"),
    ("巡目", "18巡后"),
    ("外面立直", "有立直"),
    ("顺位", "第3"),
    ("分差", "落后"),
    ("分差", "领先"),
    ("场次", "南场"),
    ("局数", "南三四"),
    ("向听", "两向听以上"),
    ("向听", "听牌"),
    ("南场分差", "南场-落后"),
    ("南场分差", "南场-领先"),
    ("听牌且有立直", "听牌有立直"),
    ("南三四落后", "是"),
    ("南三四领先", "是"),
)


def _filter(rows, axis: str, bucket: str) -> list:
    return [(feats, label) for feats, label in rows if _tags(feats)[axis] == bucket]


def _rate(hits) -> tuple[float, float, float]:
    n = len(hits)
    return (
        sum(row[0] for row in hits) / n,
        sum(row[1] for row in hits) / n,
        sum(row[2] for row in hits) / n,
    )


def _done() -> set[str]:
    found = set()
    if SUMMARY.exists():
        text = SUMMARY.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if line.strip():
                found.add(line.split("\t", 1)[0])
    for path in OUT_DIR.glob("*.pt"):
        stem = path.stem
        if "_" in stem:
            axis, bucket = stem.split("_", 1)
            found.add(f"{axis}-{bucket}")
    return found


def _append(line: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _stream(model, opt, base, shards, axis: str, bucket: str, device) -> float:
    total = _epoch(model, opt, base, device) * len(base)
    count = len(base)
    order = list(shards)
    random.shuffle(order)
    for path in order:
        rows = torch.load(path, map_location="cpu", weights_only=False)
        part = _filter(rows, axis, bucket)
        del rows
        if part:
            total += _epoch(model, opt, part, device) * len(part)
            count += len(part)
        del part
        gc.collect()
    return total / max(count, 1)


def _one(axis: str, bucket: str, shards, base_state, device) -> None:
    name = f"{axis}-{bucket}"
    saved = torch.load(CACHE, map_location="cpu", weights_only=False)
    if saved.get("feat") != FEAT:
        raise RuntimeError("缓存的特征和现在的对不上")
    fit = _filter(saved["fit"], axis, bucket)
    val = _filter(saved["val"], axis, bucket)
    test = _filter(saved["test"], axis, bucket)
    del saved
    gc.collect()
    if len(val) < 40 or len(test) < 25 or len(fit) < 500:
        print(f"跳过 {name} 训练 {len(fit)} 验证 {len(val)} 测试 {len(test)}", flush=True)
        _append(f"{name}\t跳过\t训练{len(fit)}\t验证{len(val)}\t测试{len(test)}")
        return
    model = Ranker().to(device)
    model.load_state_dict(base_state)
    base1, base2, base3 = _rate(_hits(model, val, device))
    print(
        f"==== {name} 训练 {len(fit)} 验证 {len(val)} 测试 {len(test)} "
        f"全体验证前一 {base1:.3f} 前二 {base2:.3f} 前三 {base3:.3f} ====",
        flush=True,
    )
    best_rate = base3
    best = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    improved = False
    opt = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=5e-5,
        weight_decay=1e-5,
    )
    idle = 0
    for epoch in range(1, 5):
        loss = _stream(model, opt, fit, shards, axis, bucket, device)
        top1, top2, top3 = _rate(_hits(model, val, device))
        print(
            f"{name} 第 {epoch} 轮 损失 {loss:.3f} 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}",
            flush=True,
        )
        if top3 > best_rate + 1e-12:
            best_rate = top3
            best = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
            improved = True
            idle = 0
        else:
            idle += 1
            if idle >= 2:
                break
    model.load_state_dict(best)
    t1, t2, t3 = _rate(_hits(model, test, device))
    ref = Ranker().to(device)
    ref.load_state_dict(base_state)
    r1, r2, r3 = _rate(_hits(ref, test, device))
    del ref
    path = ""
    if improved and best_rate > base3:
        target = OUT_DIR / f"{axis}_{bucket}.pt".replace("/", "-")
        torch.save(best, target)
        path = str(target)
    print(
        f"{name} 留下验证前三 {best_rate:.3f} 超过全体 {improved} "
        f"测试专训 {t1:.3f}/{t2:.3f}/{t3:.3f} 测试全体 {r1:.3f}/{r2:.3f}/{r3:.3f} {path}",
        flush=True,
    )
    _append(
        f"{name}\t验证全体 {base3:.3f}\t验证专训 {best_rate:.3f}\t超过 {int(improved)}\t"
        f"测试全体 {r3:.3f}\t测试专训 {t3:.3f}\t训练 {len(fit)}\t验证 {len(val)}\t测试 {len(test)}\t{path}"
    )
    del model, best, fit, val, test
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


class _Tee:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a", encoding="utf-8")

    def write(self, text: str) -> int:
        import sys

        sys.__stdout__.write(text)
        self.handle.write(text)
        self.handle.flush()
        return len(text)

    def flush(self) -> None:
        import sys

        sys.__stdout__.flush()
        self.handle.flush()


def main() -> None:
    import sys

    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(LOG)
    sys.stderr = sys.stdout
    seeded = {
        "牌山-后半": "牌山-后半\t验证全体 0.885\t验证专训 0.894\t超过 1\t测试全体 0.897\t测试专训 0.902\t训练 88090\t验证 898\t测试 601\t"
        + str(OUT_DIR / "牌山_后半.pt"),
        "巡目-18巡后": "巡目-18巡后\t验证全体 0.873\t验证专训 0.885\t超过 1\t测试全体 0.883\t测试专训 0.899\t训练 39755\t验证 418\t测试 298\t"
        + str(OUT_DIR / "巡目_18巡后.pt"),
        "外面立直-有立直": "外面立直-有立直\t验证全体 0.876\t验证专训 0.882\t超过 1\t测试全体 0.906\t测试专训 0.909\t训练 55142\t验证 688\t测试 308\t"
        + str(OUT_DIR / "外面立直_有立直.pt"),
        "顺位-第3": "顺位-第3\t验证全体 0.918\t验证专训 0.923\t超过 1\t测试全体 0.902\t测试专训 0.905\t训练 65208\t验证 794\t测试 389\t"
        + str(OUT_DIR / "顺位_第3.pt"),
    }
    existing = set()
    if SUMMARY.exists():
        existing = {
            line.split("\t", 1)[0]
            for line in SUMMARY.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip()
        }
    for name, line in seeded.items():
        if name not in existing:
            _append(line)
            existing.add(name)
    done = _done()
    shards = sorted(_bulk_dir().glob("shard_*.pt"))
    if len(shards) < 10:
        raise RuntimeError("分块不够")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_state = torch.load(BIG, map_location="cpu", weights_only=True)
    for axis, bucket in AXES:
        name = f"{axis}-{bucket}"
        if name in done:
            print(f"已完成 {name}", flush=True)
            continue
        _one(axis, bucket, shards, base_state, device)
    print(f"用时 {time.perf_counter() - started:.0f} 秒", flush=True)
    print(f"汇总 {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
