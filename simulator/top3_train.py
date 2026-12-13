"""在向听、现物和摸切的排序上，用牌谱把前三名覆盖往上抬。

测试的 4 副不参与训练，也不参与挑轮次。
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gc
import gzip
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch import nn

from .top3_data import FEAT, GENBUTSU, SHANTEN, TSUMO, UKEIRE, candidate_rows, pack_log
from .train_logs import EVAL_MATCHES, _ids

OUT = Path(__file__).with_name("top3.pt")
CACHE = Path(__file__).with_name("_logs") / "top3_cache.pt"
EXTRA = 240
WORKERS = 4


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEAT, 768),
            nn.ReLU(),
            nn.Linear(768, 768),
            nn.ReLU(),
            nn.Linear(768, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.prior = nn.Linear(4, 1, bias=False)
        with torch.no_grad():
            self.prior.weight.copy_(torch.tensor([[-15.0, 0.15, 4.0, 2.0]]))
        for param in self.prior.parameters():
            param.requires_grad = False

    @torch.inference_mode()
    def choose(self, view):
        rows = candidate_rows(view, view.public(), view.game.visible_counts(), view.game.draw)
        scores = self(torch.as_tensor(rows, device=self.prior.weight.device))
        return view.actions[int(scores.argmax())]

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        raw = torch.stack(
            (feats[..., SHANTEN], feats[..., UKEIRE], feats[..., GENBUTSU], feats[..., TSUMO]),
            dim=-1,
        )
        residual = torch.tanh(self.net(feats).squeeze(-1)) * 6.0
        return residual + self.prior(raw).squeeze(-1)


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "cs181-mahjong"})
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read()


def _collect(exclude: set[str], limit: int) -> list[str]:
    index = Path(__file__).with_name("_logs") / "list.cgi"
    if not index.exists():
        index.parent.mkdir(exist_ok=True)
        index.write_bytes(_fetch("https://tenhou.net/sc/raw/list.cgi"))
    blocked = {"2026120200", "2026120212", "2026120220"}
    hours = []
    for name in re.findall(r"scc(\d{10})\.html\.gz", index.read_text(encoding="utf-8")):
        if name not in blocked and name not in hours:
            hours.append(name)
    fresh = [hour for hour in hours if hour >= "2026120413"]
    older = [hour for hour in hours if hour < "2026120413"]
    found = []
    seen = set(exclude)
    for hour in fresh + older:
        url = f"https://tenhou.net/sc/raw/dat/scc{hour}.html.gz"
        try:
            text = gzip.decompress(_fetch(url)).decode("utf-8", "replace")
        except Exception as exc:
            print(f"索引失败 {hour} {exc}", flush=True)
            continue
        for line in text.split("<br>"):
            if "四鳳南喰赤" not in line:
                continue
            match = re.search(r"log=([0-9a-z-]+)", line)
            if match is None or match.group(1) in seen:
                continue
            seen.add(match.group(1))
            found.append(match.group(1))
            if len(found) >= limit:
                return found
    return found


def more() -> None:
    started = time.perf_counter()
    saved = torch.load(CACHE, map_location="cpu", weights_only=False)
    if saved.get("feat") != FEAT:
        raise RuntimeError("缓存的特征和现在的对不上")
    exclude = set(saved["fit_ids"]) | set(saved["val_ids"]) | set(saved["test_ids"])
    new_ids = _collect(exclude, 200)
    print(f"再加牌谱 {len(new_ids)}", flush=True)
    if len(new_ids) < 20:
        raise RuntimeError("新牌谱太少")
    extra, errors = _gather(new_ids)
    print(f"新样本 {len(extra)} 失败局 {errors}", flush=True)
    fit = saved["fit"] + extra
    val = saved["val"]
    test = saved["test"]
    saved["fit"] = fit
    saved["fit_ids"] = list(saved["fit_ids"]) + new_ids
    broke = _patterns(fit)[1]
    print(f"退听多放一份 {len(broke)}", flush=True)
    train_rows = fit + broke
    temporary = CACHE.with_suffix(".tmp")
    torch.save(saved, temporary)
    temporary.replace(CACHE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ranker().to(device)
    model.load_state_dict(torch.load(OUT, map_location=device, weights_only=True))
    top1, top2, top3 = _coverage(model, val, device)
    print(f"加数据前 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    best_rate = top3
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    opt = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=1e-4, weight_decay=1e-5)
    idle = 0
    for epoch in range(1, 11):
        loss = _epoch(model, opt, train_rows, device)
        top1, top2, top3 = _coverage(model, val, device)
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
    top1, top2, top3 = _coverage(model, test, device)
    elapsed = time.perf_counter() - started
    print(f"用时 {elapsed:.0f} 秒", flush=True)
    print(f"测试 {len(test)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    print(f"权重 {OUT}", flush=True)


def _extra(exclude: set[str]) -> list[str]:
    return _collect(exclude, EXTRA)


def _gather(ids: list[str]) -> tuple[list, int]:
    packed = []
    errors = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for index, (rows, failed) in enumerate(pool.map(pack_log, ids), start=1):
            packed.extend((torch.from_numpy(feats), label) for feats, label in rows)
            errors += failed
            if index % 10 == 0 or index == len(ids):
                print(f"读入 {index}/{len(ids)} 样本 {len(packed)} 失败局 {errors}", flush=True)
    return packed, errors


def _coverage(model: Ranker, samples, device: torch.device) -> tuple[float, float, float]:
    hit1 = hit2 = hit3 = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(samples), 256):
            chunk = samples[start:start + 256]
            width = max(len(feats) for feats, _ in chunk)
            data = torch.zeros(len(chunk), width, FEAT, device=device)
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


_BLOCKS = (
    (0, 34),
    (34, 68),
    (71, 105),
    (105, 139),
    (142, 176),
    (176, 210),
    (213, 247),
    (247, 281),
    (298, 332),
    (332, 366),
    (367, 401),
    (401, 435),
)
_SUITS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def _permute_suits(data: torch.Tensor) -> torch.Tensor:
    choice = torch.randint(0, len(_SUITS), (data.shape[0],))
    out = data.clone()
    for which, order in enumerate(_SUITS):
        if order == (0, 1, 2):
            continue
        rows = choice == which
        if not bool(rows.any()):
            continue
        for start, end in _BLOCKS:
            block = out[rows, :, start:end].clone()
            for dst, src in enumerate(order):
                out[rows, :, start + 9 * dst:start + 9 * (dst + 1)] = block[:, :, 9 * src:9 * (src + 1)]
    return out


def _check_permute() -> None:
    sample = torch.arange(FEAT, dtype=torch.float32).view(1, 1, FEAT)
    order = (1, 0, 2)
    out = sample.clone()
    for start, end in _BLOCKS:
        block = out[0, :, start:end].clone()
        for dst, src in enumerate(order):
            out[0, :, start + dst * 9:start + (dst + 1) * 9] = block[:, src * 9:(src + 1) * 9]
    hand = 367
    if not torch.equal(out[0, 0, hand + 9:hand + 18], sample[0, 0, hand:hand + 9]):
        raise RuntimeError("花色对调没有把万换成筒")
    if not torch.equal(out[0, 0, hand + 27:hand + 34], sample[0, 0, hand + 27:hand + 34]):
        raise RuntimeError("花色对调改动了字牌")
    if float(out[0, 0, SHANTEN]) != float(sample[0, 0, SHANTEN]):
        raise RuntimeError("花色对调改动了向听")


def _epoch(model, opt, samples, device) -> float:
    random.shuffle(samples)
    model.train()
    total = 0.0
    batch = 64
    for start in range(0, len(samples), batch):
        chunk = samples[start:start + batch]
        width = max(len(feats) for feats, _ in chunk)
        data = torch.zeros(len(chunk), width, FEAT)
        mask = torch.zeros(len(chunk), width, dtype=torch.bool)
        labels = torch.empty(len(chunk), dtype=torch.long, device=device)
        for index, (feats, label) in enumerate(chunk):
            data[index, :len(feats)] = feats
            mask[index, :len(feats)] = True
            labels[index] = label
        data = _permute_suits(data).to(device)
        mask = mask.to(device)
        opt.zero_grad()
        scores = model(data).masked_fill(~mask, -1e9)
        loss = torch.nn.functional.cross_entropy(scores, labels)
        loss.backward()
        opt.step()
        total += float(loss) * len(chunk)
    return total / len(samples)


def _load(fit_ids, val_ids, test_ids):
    if CACHE.exists():
        saved = torch.load(CACHE, map_location="cpu", weights_only=False)
        if saved.get("feat") == FEAT and saved.get("fit_ids") == fit_ids and saved.get("test_ids") == test_ids:
            print(f"用缓存 {CACHE}", flush=True)
            return saved["fit"], saved["val"], saved["test"]
    print(f"训练牌谱 {len(fit_ids)} 验证 {len(val_ids)} 测试 {len(test_ids)}", flush=True)
    fit, fit_err = _gather(fit_ids)
    val, val_err = _gather(val_ids)
    test, test_err = _gather(test_ids)
    print(f"样本 训练 {len(fit)} 验证 {len(val)} 测试 {len(test)} 失败局 {fit_err + val_err + test_err}", flush=True)
    CACHE.parent.mkdir(exist_ok=True)
    torch.save({"feat": FEAT, "fit_ids": fit_ids, "val_ids": val_ids, "test_ids": test_ids, "fit": fit, "val": val, "test": test}, CACHE)
    return fit, val, test


def main() -> None:
    started = time.perf_counter()
    base = _ids()
    test_ids = base[-EVAL_MATCHES:]
    train_ids = base[:-EVAL_MATCHES]
    more = _extra(set(base))
    print(f"原训练 {len(train_ids)} 新牌谱 {len(more)} 测试 {len(test_ids)}", flush=True)
    train_ids = train_ids + more
    val_ids = train_ids[-8:]
    fit_ids = train_ids[:-8]
    fit, val, test = _load(fit_ids, val_ids, test_ids)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ranker().to(device)
    opt = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=3e-4, weight_decay=1e-5)
    best_rate = -1.0
    best = None
    idle = 0
    for epoch in range(16):
        if epoch == 0:
            loss = 0.0
        else:
            loss = _epoch(model, opt, fit, device)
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
    train1, _, train3 = _coverage(model, fit, device)
    elapsed = time.perf_counter() - started
    print(f"用时 {elapsed:.0f} 秒", flush=True)
    print(f"测试 {len(test)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    print(f"训练 {len(fit)} 前一 {train1:.3f} 前三 {train3:.3f}", flush=True)
    print(f"权重 {OUT}", flush=True)


def _cached():
    saved = torch.load(CACHE, map_location="cpu", weights_only=False)
    if saved.get("feat") != FEAT:
        raise RuntimeError("缓存的特征和现在的对不上")
    return saved["fit"], saved["val"], saved["test"]


def _hard_copies(model, samples, device):
    extra = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(samples), 256):
            chunk = samples[start:start + 256]
            width = max(len(feats) for feats, _ in chunk)
            data = torch.zeros(len(chunk), width, FEAT, device=device)
            mask = torch.zeros(len(chunk), width, dtype=torch.bool, device=device)
            labels = []
            for index, (feats, label) in enumerate(chunk):
                data[index, :len(feats)] = feats
                mask[index, :len(feats)] = True
                labels.append(label)
            scores = model(data).masked_fill(~mask, -1e9)
            chosen = scores.topk(min(3, width), dim=1).indices
            for index, label in enumerate(labels):
                if label not in chosen[index].tolist()[:3]:
                    extra.append(chunk[index])
    print(f"前三之外 {len(extra)}", flush=True)
    return samples + extra + extra


def _patterns(samples):
    safer = []
    broke = []
    for feats, label in samples:
        shanten = feats[:, SHANTEN]
        best = float(shanten.min())
        chosen = float(shanten[label])
        if best < 0.5 and best + 0.5 < chosen < best + 1.5:
            broke.append((feats, label))
        if chosen > best + 0.5 or float(feats[0, UKEIRE + 9]) * 3.0 < 1:
            continue
        same = (shanten - best).abs() < 0.5
        if int(same.sum()) < 2:
            continue
        live = same & (feats[:, GENBUTSU] < 0.5) & (feats[:, UKEIRE + 3] < 0.5)
        if not bool(live.any()):
            continue
        rich = int(torch.arange(len(feats))[live][int(feats[:, UKEIRE][live].argmax())])
        if rich == label:
            continue
        if float(feats[label, UKEIRE + 6]) > float(feats[rich, UKEIRE + 6]) + 0.2 and float(feats[label, UKEIRE]) + 0.3 < float(feats[rich, UKEIRE]):
            safer.append((feats, label))
    return safer, broke


def guide() -> None:
    started = time.perf_counter()
    fit, val, test = _cached()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ranker().to(device)
    model.load_state_dict(torch.load(OUT, map_location=device, weights_only=True))
    safer, broke = _patterns(fit)
    val_safer, val_broke = _patterns(val)
    print(f"加重 看见更多 {len(safer)} 听牌退回 {len(broke)}", flush=True)
    print(f"验证里 看见更多 {len(val_safer)} 听牌退回 {len(val_broke)}", flush=True)
    base1, base2, base3 = _coverage(model, val, device)
    safe1, _, _ = _coverage(model, val_safer, device) if val_safer else (0.0, 0.0, 0.0)
    broke1, _, _ = _coverage(model, val_broke, device) if val_broke else (0.0, 0.0, 0.0)
    print(f"引导前 验证前三 {base3:.3f} 看见更多前一 {safe1:.3f} 退听前一 {broke1:.3f}", flush=True)
    best_guide = safe1 + broke1
    best_rate = base3
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    mixed = fit + safer * 2 + broke * 3
    opt = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=5e-5, weight_decay=1e-5)
    for epoch in range(1, 4):
        loss = _epoch(model, opt, mixed, device)
        top1, top2, top3 = _coverage(model, val, device)
        safe1, _, _ = _coverage(model, val_safer, device) if val_safer else (0.0, 0.0, 0.0)
        broke1, _, _ = _coverage(model, val_broke, device) if val_broke else (0.0, 0.0, 0.0)
        print(
            f"第 {epoch} 轮 损失 {loss:.3f} 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f} 看见更多前一 {safe1:.3f} 退听前一 {broke1:.3f}",
            flush=True,
        )
        if top3 + 0.008 >= base3 and safe1 + broke1 > best_guide:
            best_guide = safe1 + broke1
            best_rate = top3
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if top3 + 0.012 < base3:
            break
    model.load_state_dict(best)
    torch.save(best, OUT)
    top1, top2, top3 = _coverage(model, test, device)
    elapsed = time.perf_counter() - started
    print(f"用时 {elapsed:.0f} 秒", flush=True)
    print(f"留下的验证前三 {best_rate:.3f}", flush=True)
    print(f"测试 {len(test)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    print(f"权重 {OUT}", flush=True)


def resume() -> None:
    _check_permute()
    started = time.perf_counter()
    fit, val, test = _cached()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ranker().to(device)
    model.load_state_dict(torch.load(OUT, map_location=device, weights_only=True))
    top1, top2, top3 = _coverage(model, val, device)
    print(f"接着训练 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    best_rate = top3
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    with torch.no_grad():
        model.prior.weight[0, 0] = -9.0
    fit = _hard_copies(model, fit, device)
    opt = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=1e-4, weight_decay=1e-5)
    idle = 0
    for epoch in range(1, 17):
        loss = _epoch(model, opt, fit, device)
        top1, top2, top3 = _coverage(model, val, device)
        print(f"第 {epoch} 轮 损失 {loss:.3f} 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
        if top3 > best_rate:
            best_rate = top3
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            idle = 0
        else:
            idle += 1
            if idle >= 6:
                break
    model.load_state_dict(best)
    torch.save(best, OUT)
    top1, top2, top3 = _coverage(model, test, device)
    elapsed = time.perf_counter() - started
    print(f"用时 {elapsed:.0f} 秒", flush=True)
    print(f"测试 {len(test)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    print(f"权重 {OUT}", flush=True)


def _bulk_dir() -> Path:
    return Path(__file__).with_name("_logs") / "bulk"


def _new_ids(exclude: set[str]) -> list[str]:
    folder = _bulk_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "ids.txt"
    if path.exists():
        found = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if found:
            print(f"沿用已列出的新牌谱 {len(found)}", flush=True)
            return found
    found = _collect(exclude, 100000)
    path.write_text("\n".join(found), encoding="utf-8")
    return found


def _ensure_shards(ids: list[str]) -> list[Path]:
    folder = _bulk_dir()
    games = 80
    paths = sorted(folder.glob("shard_*.pt"))
    done = len(paths) * games
    remain = ids[min(done, len(ids)):]
    print(f"分块 {len(paths)} 还要读 {len(remain)}", flush=True)
    if not remain:
        return paths
    packed = []
    errors = 0
    shard_index = len(paths)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for index, (rows, failed) in enumerate(pool.map(pack_log, remain), start=1):
            packed.extend((torch.from_numpy(feats), label) for feats, label in rows)
            errors += failed
            finished = index == len(remain) or index % games == 0
            if index % 10 == 0 or finished:
                print(f"读入 {index}/{len(remain)} 暂存 {len(packed)} 失败局 {errors}", flush=True)
            if finished and packed:
                path = folder / f"shard_{shard_index:04d}.pt"
                torch.save(packed, path)
                paths.append(path)
                packed = []
                shard_index += 1
                gc.collect()
    return paths


def _stream_epoch(model, opt, base, shards, device) -> float:
    total = _epoch(model, opt, base, device) * len(base)
    count = len(base)
    order = list(shards)
    random.shuffle(order)
    for path in order:
        rows = torch.load(path, map_location="cpu", weights_only=False)
        total += _epoch(model, opt, rows, device) * len(rows)
        count += len(rows)
        del rows
    return total / count


def _take_misses(model, samples, device, found: list, limit: int) -> None:
    if len(found) >= limit:
        return
    model.eval()
    with torch.no_grad():
        for start in range(0, len(samples), 256):
            chunk = samples[start:start + 256]
            width = max(len(feats) for feats, _ in chunk)
            data = torch.zeros(len(chunk), width, FEAT, device=device)
            mask = torch.zeros(len(chunk), width, dtype=torch.bool, device=device)
            labels = []
            for index, (feats, label) in enumerate(chunk):
                data[index, :len(feats)] = feats
                mask[index, :len(feats)] = True
                labels.append(label)
            scores = model(data).masked_fill(~mask, -1e9)
            chosen = scores.topk(min(3, width), dim=1).indices
            for index, label in enumerate(labels):
                if label not in chosen[index].tolist()[:3]:
                    found.append(chunk[index])
                    if len(found) >= limit:
                        return


def bulk() -> None:
    started = time.perf_counter()
    saved = torch.load(CACHE, map_location="cpu", weights_only=False)
    if saved.get("feat") != FEAT:
        raise RuntimeError("缓存的特征和现在的对不上")
    exclude = set(saved["fit_ids"]) | set(saved["val_ids"]) | set(saved["test_ids"])
    print(f"已有样本 {len(saved['fit'])}", flush=True)
    new_ids = _new_ids(exclude)
    print(f"再加牌谱 {len(new_ids)}", flush=True)
    del saved
    gc.collect()
    shards = _ensure_shards(new_ids)
    saved = torch.load(CACHE, map_location="cpu", weights_only=False)
    fit = saved["fit"]
    val = saved["val"]
    test = saved["test"]
    del saved
    gc.collect()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ranker().to(device)
    model.load_state_dict(torch.load(OUT, map_location=device, weights_only=True))
    top1, top2, top3 = _coverage(model, val, device)
    print(f"加数据前 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    best_rate = top3
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    opt = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=1e-4, weight_decay=1e-5)
    idle = 0
    for epoch in range(1, 6):
        loss = _stream_epoch(model, opt, fit, shards, device)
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
    found = []
    _take_misses(model, fit, device, found, 100000)
    for path in shards:
        rows = torch.load(path, map_location="cpu", weights_only=False)
        _take_misses(model, rows, device, found, 100000)
        del rows
        if len(found) >= 100000:
            break
    print(f"前三之外 {len(found)}", flush=True)
    precise = found + found + fit[::8]
    opt = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=5e-5, weight_decay=1e-5)
    idle = 0
    for epoch in range(1, 5):
        loss = _epoch(model, opt, precise, device)
        top1, top2, top3 = _coverage(model, val, device)
        print(f"精调第 {epoch} 轮 损失 {loss:.3f} 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
        if top3 > best_rate:
            best_rate = top3
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            idle = 0
        else:
            idle += 1
            if idle >= 2:
                break
    model.load_state_dict(best)
    torch.save(best, OUT)
    top1, top2, top3 = _coverage(model, test, device)
    elapsed = time.perf_counter() - started
    print(f"用时 {elapsed:.0f} 秒", flush=True)
    print(f"留下的验证前三 {best_rate:.3f}", flush=True)
    print(f"测试 {len(test)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    print(f"权重 {OUT}", flush=True)


def again() -> None:
    started = time.perf_counter()
    saved = torch.load(CACHE, map_location="cpu", weights_only=False)
    if saved.get("feat") != FEAT:
        raise RuntimeError("缓存的特征和现在的对不上")
    fit = saved["fit"]
    val = saved["val"]
    test = saved["test"]
    del saved
    gc.collect()
    shards = sorted(_bulk_dir().glob("shard_*.pt"))
    if len(shards) < 10:
        raise RuntimeError("分块不够")
    print(f"样本 {len(fit)} 分块 {len(shards)}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Ranker().to(device)
    model.load_state_dict(torch.load(OUT, map_location=device, weights_only=True))
    top1, top2, top3 = _coverage(model, val, device)
    print(f"接着训练 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    best_rate = top3
    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    opt = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=1e-4, weight_decay=1e-5)
    idle = 0
    for epoch in range(1, 5):
        loss = _stream_epoch(model, opt, fit, shards, device)
        top1, top2, top3 = _coverage(model, val, device)
        print(f"第 {epoch} 轮 损失 {loss:.3f} 验证前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
        if top3 > best_rate:
            best_rate = top3
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            idle = 0
        else:
            idle += 1
            if idle >= 2:
                break
    model.load_state_dict(best)
    torch.save(best, OUT)
    top1, top2, top3 = _coverage(model, test, device)
    elapsed = time.perf_counter() - started
    print(f"用时 {elapsed:.0f} 秒", flush=True)
    print(f"留下的验证前三 {best_rate:.3f}", flush=True)
    print(f"测试 {len(test)} 前一 {top1:.3f} 前二 {top2:.3f} 前三 {top3:.3f}", flush=True)
    print(f"权重 {OUT}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "resume":
        resume()
    elif len(sys.argv) > 1 and sys.argv[1] == "more":
        more()
    elif len(sys.argv) > 1 and sys.argv[1] == "guide":
        guide()
    elif len(sys.argv) > 1 and sys.argv[1] == "bulk":
        bulk()
    elif len(sys.argv) > 1 and sys.argv[1] == "again":
        again()
    else:
        main()
