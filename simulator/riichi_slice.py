"""外面有人立直时的弃牌排序。

场况是向听、进张、现物、筋、点棒、分差和巡目，再加上打出后的手牌张数。
权重写在 riichi_slice.pt，不改 top3.pt。
测试的 4 副不参与训练，也不参与挑轮次。
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import torch
from torch import nn

from .top3_data import FEAT, GENBUTSU, SHANTEN, TSUMO, UKEIRE
from .top3_train import CACHE, Ranker, _bulk_dir, _coverage

OUT = Path(__file__).with_name("riichi_slice.pt")
BIG = Path(__file__).with_name("top3.pt")
SLICE_CACHE = Path(__file__).with_name("_logs") / "riichi_slice_cache.pt"
WIDTH = 85
HAND = 367
RIICHI = FEAT - 1
SCORES = 281
KYOKU = 285
HONBA = 286
STICKS = 287
LIVE = 288
SEAT = 290
RIVER = 298
KIND = 401


class SliceRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.prior = nn.Linear(4, 1, bias=False)
        with torch.no_grad():
            self.prior.weight.copy_(torch.tensor([[-9.0, 0.15, 4.0, 2.0]]))
        for param in self.prior.parameters():
            param.requires_grad = False

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        residual = torch.tanh(self.net(feats).squeeze(-1)) * 6.0
        return residual + self.prior(feats[..., :4]).squeeze(-1)


def _facing(feats: torch.Tensor) -> bool:
    return float(feats[0, RIICHI]) > 0.0


def _compact(feats: torch.Tensor) -> torch.Tensor:
    scores = feats[0, SCORES:SCORES + 4]
    seat = int(torch.argmax(feats[0, SEAT:SEAT + 4]).item())
    dealer = (4 - seat) % 4
    honba = float(feats[0, HONBA])
    sticks = float(feats[0, STICKS])
    kinds = torch.argmax(feats[:, KIND:KIND + 34], dim=1)
    pay = torch.zeros(len(feats))
    for offset in (1, 2, 3):
        start = (offset - 1) * 71
        if float(feats[0, start + 68]) <= 0.0:
            continue
        base = (2900.0 if offset == dealer else 2000.0) + 300.0 * honba + 1000.0 * sticks
        river = feats[0, start:start + 34]
        pay = pay + base * (river[kinds] <= 0).to(pay.dtype)
    turn = float(feats[0, RIVER:RIVER + 34].sum()) / 18.0
    columns = (
        feats[:, SHANTEN],
        feats[:, UKEIRE],
        feats[:, GENBUTSU],
        feats[:, TSUMO],
        feats[:, UKEIRE + 3],
        pay / 10000.0,
        (scores[1:].max() - scores[0]).expand(len(feats)),
        feats[:, KYOKU] / 7.0,
        torch.full((len(feats),), turn),
        feats[:, LIVE] / 70.0,
        feats[:, SHANTEN - 2],
        feats[:, SHANTEN - 1],
        feats[:, RIICHI],
        scores[0].expand(len(feats)),
        feats[:, UKEIRE + 5],
        feats[:, UKEIRE + 6],
        feats[:, UKEIRE + 4],
    )
    table = torch.stack(columns, dim=1)
    return torch.cat((table, feats[:, HAND:HAND + 34], feats[:, KIND:KIND + 34]), dim=1)


def _check() -> None:
    _check_permute()
    if (SHANTEN, UKEIRE, GENBUTSU, TSUMO, RIICHI) != (437, 438, 439, 440, 447):
        raise RuntimeError("特征和立直标记的位置对不上")
    feats = torch.zeros(2, FEAT)
    feats[:, 68] = 1.0
    feats[:, 0] = 1.0
    feats[0, KIND] = 1.0
    feats[1, KIND + 1] = 1.0
    feats[:, RIICHI] = 1.0 / 3.0
    feats[:, SCORES:SCORES + 4] = 1.0
    feats[:, SEAT] = 1.0
    feats[:, SHANTEN] = 1.0
    small = _compact(feats)
    if small.shape != (2, WIDTH) or WIDTH != 17 + 68:
        raise RuntimeError("立直后的特征宽度不对")
    if float(small[0, 5]) != 0.0 or abs(float(small[1, 5]) - 0.2) > 1e-5:
        raise RuntimeError("现物的点棒没有归零")
    if float(small[0, 2]) != float(feats[0, GENBUTSU]):
        raise RuntimeError("现物没有原样留下")


def _keep(rows, full: bool) -> tuple[list, list]:
    kept_full = []
    small = []
    for feats, label in rows:
        if not _facing(feats):
            continue
        if full:
            kept_full.append((feats, label))
        small.append((_compact(feats), label))
    return kept_full, small


_SUITS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
_HAND = 17
_KIND = 51


def _permute_suits(data: torch.Tensor) -> torch.Tensor:
    choice = torch.randint(0, len(_SUITS), (data.shape[0],))
    out = data.clone()
    for which, order in enumerate(_SUITS):
        if order == (0, 1, 2):
            continue
        rows = choice == which
        if not bool(rows.any()):
            continue
        for start in (_HAND, _KIND):
            block = out[rows, :, start:start + 27].clone()
            for dst, src in enumerate(order):
                out[rows, :, start + 9 * dst:start + 9 * (dst + 1)] = block[:, :, 9 * src:9 * (src + 1)]
    return out


def _check_permute() -> None:
    sample = torch.arange(WIDTH, dtype=torch.float32).view(1, 1, WIDTH)
    order = (1, 0, 2)
    out = sample.clone()
    for start in (_HAND, _KIND):
        block = out[0, :, start:start + 27].clone()
        for dst, src in enumerate(order):
            out[0, :, start + 9 * dst:start + 9 * (dst + 1)] = block[:, 9 * src:9 * (src + 1)]
    if not torch.equal(out[0, 0, _HAND + 9:_HAND + 18], sample[0, 0, _HAND:_HAND + 9]):
        raise RuntimeError("花色对调没有把万换成筒")
    if not torch.equal(out[0, 0, _HAND + 27:_HAND + 34], sample[0, 0, _HAND + 27:_HAND + 34]):
        raise RuntimeError("花色对调改动了字牌")
    if not torch.equal(out[0, 0, :_HAND], sample[0, 0, :_HAND]):
        raise RuntimeError("花色对调改动了向听和现物")


def _epoch(model, opt, samples, device, permute: bool = False) -> float:
    order = torch.randperm(len(samples)).tolist()
    model.train()
    total = 0.0
    batch = 256
    for start in range(0, len(order), batch):
        chunk = [samples[index] for index in order[start:start + batch]]
        width = max(len(feats) for feats, _ in chunk)
        data = torch.zeros(len(chunk), width, WIDTH)
        mask = torch.zeros(len(chunk), width, dtype=torch.bool)
        labels = torch.empty(len(chunk), dtype=torch.long)
        for index, (feats, label) in enumerate(chunk):
            data[index, :len(feats)] = feats
            mask[index, :len(feats)] = True
            labels[index] = label
        if permute:
            data = _permute_suits(data)
        data = data.to(device)
        mask = mask.to(device)
        labels = labels.to(device)
        opt.zero_grad()
        scores = model(data).masked_fill(~mask, -1e9)
        loss = torch.nn.functional.cross_entropy(scores, labels)
        loss.backward()
        opt.step()
        total += float(loss) * len(chunk)
    return total / len(samples)


def _slice_coverage(model, samples, device) -> tuple[float, float, float]:
    hit1 = hit2 = hit3 = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(samples), 256):
            chunk = samples[start:start + 256]
            width = max(len(feats) for feats, _ in chunk)
            data = torch.zeros(len(chunk), width, WIDTH, device=device)
            mask = torch.zeros(len(chunk), width, dtype=torch.bool, device=device)
            labels = []
            for index, (feats, label) in enumerate(chunk):
                data[index, :len(feats)] = feats
                mask[index, :len(feats)] = True
                labels.append(label)
            scores = model(data).masked_fill(~mask, -1e9)
            chosen = scores.topk(min(3, width), dim=1).indices
            for index, label in enumerate(labels):
                order = chosen[index].tolist()
                if order[0] == label:
                    hit1 += 1
                if label in order[:2]:
                    hit2 += 1
                if label in order[: min(3, width)]:
                    hit3 += 1
    total = len(samples)
    return hit1 / total, hit2 / total, hit3 / total


def _cached():
    if not SLICE_CACHE.exists():
        return None
    saved = torch.load(SLICE_CACHE, map_location="cpu", weights_only=False)
    if saved.get("width") != WIDTH:
        return None
    return saved["fit"], saved["val"], saved["test"]


def main() -> None:
    started = time.perf_counter()
    _check()
    cached = _cached()
    if cached is not None:
        fit, val, test = cached
        print(f"用立直后缓存 训练 {len(fit)} 验证 {len(val)} 测试 {len(test)}", flush=True)
        _train(fit, val, test, started)
        return
    saved = torch.load(CACHE, map_location="cpu", weights_only=False)
    if saved.get("feat") != FEAT:
        raise RuntimeError("缓存的特征和现在的对不上")
    fit = _keep(saved["fit"], False)[1]
    val_full, val = _keep(saved["val"], True)
    test_full, test = _keep(saved["test"], True)
    print(f"缓存里立直后 训练 {len(fit)} 验证 {len(val)} 测试 {len(test)}", flush=True)
    del saved
    gc.collect()
    shards = sorted(_bulk_dir().glob("shard_*.pt"))
    if len(shards) < 10:
        raise RuntimeError("分块不够")
    for index, path in enumerate(shards, start=1):
        rows = torch.load(path, map_location="cpu", weights_only=False)
        fit.extend(_keep(rows, False)[1])
        print(f"分块 {index}/{len(shards)} 立直后训练 {len(fit)}", flush=True)
        del rows
        gc.collect()
    SLICE_CACHE.parent.mkdir(exist_ok=True)
    torch.save({"width": WIDTH, "fit": fit, "val": val, "test": test}, SLICE_CACHE)
    if len(val) < 20 or len(test) < 20:
        raise RuntimeError("留出的立直后太少")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    big = Ranker().to(device)
    big.load_state_dict(torch.load(BIG, map_location=device, weights_only=True))
    base = _coverage(big, val_full, device)
    held = _coverage(big, test_full, device)
    print(f"大模型 验证 {len(val_full)} 前一 {base[0]:.3f} 前二 {base[1]:.3f} 前三 {base[2]:.3f}", flush=True)
    print(f"大模型 测试 {len(test_full)} 前一 {held[0]:.3f} 前二 {held[1]:.3f} 前三 {held[2]:.3f}", flush=True)
    del big, val_full, test_full
    gc.collect()
    _train(fit, val, test, started)


def _train(fit, val, test, started: float) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SliceRanker().to(device)
    top1, top2, top3 = _slice_coverage(model, val, device)
    print(f"先验 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    best_rate = top3
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    opt = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=3e-4, weight_decay=1e-5)
    idle = 0
    for epoch in range(1, 13):
        loss = _epoch(model, opt, fit, device)
        top1, top2, top3 = _slice_coverage(model, val, device)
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
    top1, top2, top3 = _slice_coverage(model, test, device)
    elapsed = time.perf_counter() - started
    print(f"用时 {elapsed:.0f} 秒", flush=True)
    print(f"留下的验证前三 {best_rate:.3f}", flush=True)
    print(f"测试 {len(test)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    print(f"权重 {OUT}", flush=True)


def again() -> None:
    started = time.perf_counter()
    _check()
    cached = _cached()
    if cached is None:
        raise RuntimeError("没有立直后缓存")
    fit, val, test = cached
    print(f"接着训 训练 {len(fit)} 验证 {len(val)} 测试 {len(test)}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SliceRanker().to(device)
    model.load_state_dict(torch.load(OUT, map_location=device, weights_only=True))
    top1, top2, top3 = _slice_coverage(model, val, device)
    print(f"开训 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    best_rate = top3
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    opt = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=1e-4, weight_decay=1e-5)
    idle = 0
    for epoch in range(1, 17):
        loss = _epoch(model, opt, fit, device, permute=True)
        top1, top2, top3 = _slice_coverage(model, val, device)
        print(f"第 {epoch} 轮 损失 {loss:.3f} 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
        if top3 > best_rate:
            best_rate = top3
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            idle = 0
        else:
            idle += 1
            if idle >= 4:
                break
    model.load_state_dict(best)
    torch.save(best, OUT)
    top1, top2, top3 = _slice_coverage(model, test, device)
    elapsed = time.perf_counter() - started
    print(f"用时 {elapsed:.0f} 秒", flush=True)
    print(f"留下的验证前三 {best_rate:.3f}", flush=True)
    print(f"测试 {len(test)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    print(f"权重 {OUT}", flush=True)


def score() -> None:
    saved = torch.load(SLICE_CACHE, map_location="cpu", weights_only=False)
    if saved.get("width") != WIDTH:
        raise RuntimeError("立直后缓存的宽度对不上")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SliceRanker().to(device)
    model.load_state_dict(torch.load(OUT, map_location=device, weights_only=True))
    for name, rows in (("验证", saved["val"]), ("测试", saved["test"])):
        top1, top2, top3 = _slice_coverage(model, rows, device)
        print(f"{name} {len(rows)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        _check()
        print("核对通过", flush=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "score":
        score()
    elif len(sys.argv) > 1 and sys.argv[1] == "again":
        again()
    else:
        main()
