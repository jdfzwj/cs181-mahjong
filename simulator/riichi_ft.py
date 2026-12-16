"""只在外面有人立直的弃牌上，接着微调完整 448 维排序。

不改 top3.pt。权重写在 riichi_ft.pt。
测试的 4 副不参与训练，也不参与挑轮次。
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import torch

from .top3_data import FEAT
from .top3_train import CACHE, Ranker, _bulk_dir, _coverage, _epoch

OUT = Path(__file__).with_name("riichi_ft.pt")
BASE = Path(__file__).with_name("top3.pt")
RIICHI = FEAT - 1


def _facing(rows) -> list:
    return [(feats, label) for feats, label in rows if float(feats[0, RIICHI]) > 0.0]


def _stream(model, opt, base, shards, device) -> float:
    total = _epoch(model, opt, base, device) * len(base)
    count = len(base)
    order = list(shards)
    import random

    random.shuffle(order)
    for path in order:
        rows = torch.load(path, map_location="cpu", weights_only=False)
        facing = _facing(rows)
        del rows
        if facing:
            total += _epoch(model, opt, facing, device) * len(facing)
            count += len(facing)
        del facing
        gc.collect()
    return total / count


def _run(from_base: bool) -> None:
    started = time.perf_counter()
    saved = torch.load(CACHE, map_location="cpu", weights_only=False)
    if saved.get("feat") != FEAT:
        raise RuntimeError("缓存的特征和现在的对不上")
    fit = _facing(saved["fit"])
    val = _facing(saved["val"])
    test = _facing(saved["test"])
    print(f"缓存里立直后 训练 {len(fit)} 验证 {len(val)} 测试 {len(test)}", flush=True)
    del saved
    gc.collect()
    shards = sorted(_bulk_dir().glob("shard_*.pt"))
    if len(shards) < 10:
        raise RuntimeError("分块不够")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ranker().to(device)
    with torch.no_grad():
        model.prior.weight.copy_(torch.tensor([[-9.0, 0.15, 4.0, 2.0]], device=device))
    if from_base:
        model.load_state_dict(torch.load(BASE, map_location=device, weights_only=True))
        rate = 5e-5
        print("从全体权重接着微调", flush=True)
    else:
        rate = 1e-4
        print("立直后从头训完整网络", flush=True)
    top1, top2, top3 = _coverage(model, val, device)
    print(f"开训 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    best_rate = top3
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    opt = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=rate, weight_decay=1e-5)
    idle = 0
    for epoch in range(1, 9):
        loss = _stream(model, opt, fit, shards, device)
        top1, top2, top3 = _coverage(model, val, device)
        print(f"第 {epoch} 轮 损失 {loss:.3f} 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
        if top3 > best_rate:
            best_rate = top3
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            idle = 0
        else:
            idle += 1
            if idle >= 3:
                break
    model.load_state_dict(best)
    torch.save(best, OUT)
    top1, top2, top3 = _coverage(model, test, device)
    held = None
    if BASE.exists():
        base = Ranker().to(device)
        base.load_state_dict(torch.load(BASE, map_location=device, weights_only=True))
        held = _coverage(base, test, device)
        print(f"全体权重 测试前一 {held[0]:.3f} 前二 {held[1]:.3f} 前三 {held[2]:.3f}", flush=True)
    elapsed = time.perf_counter() - started
    print(f"用时 {elapsed:.0f} 秒", flush=True)
    print(f"留下的验证前三 {best_rate:.3f}", flush=True)
    print(f"测试 {len(test)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    print(f"权重 {OUT}", flush=True)


if __name__ == "__main__":
    _run(from_base=len(sys.argv) > 1 and sys.argv[1] == "tune")
