"""按半庄或独立种子聚类，比较同一场景中的配对差，并在 B 完成后锁定策略。"""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .continuation import config
from .metrics import summarize
from .round_one import digest, protocol, save


def interval(values, weights, clusters):
    """对配对差的加权和与权重和一起做整簇自助抽样。"""
    _, ids = np.unique(clusters, return_inverse=True)
    mass = np.bincount(ids, weights)
    sums = np.bincount(ids, weights * values)
    rng = np.random.default_rng(181)
    means = []
    for _ in range(40):
        indices = rng.integers(len(mass), size=(100, len(mass)))
        means.extend(sums[indices].sum(1) / mass[indices].sum(1))
    return dict(delta=float(sums.sum() / mass.sum()), ci95=np.quantile(means, [.025, .975]).tolist())


def timing(times, depths):
    return dict(decisions=len(times), p50_ms=float(np.median(times)) if times else None,
                p95_ms=float(np.percentile(times, 95)) if times else None,
                over_budget=sum(t > 100 for t in times), completed_depth=dict(depths))


def validation(rows, names, full):
    weights = np.array([row["weight"] for row in rows], float)
    deals = [r["deal"] for r in rows]
    fields = ["net", "win", "deal_in", "estimated"] + (["rank", "fourth", "score"] if full else [])
    result = dict(scenarios=len(rows), games=len(set(deals)), weight_sum=float(weights.sum()),
                  policies={}, comparisons={}, failures=[])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        for k, v in row["groups"].items():
            groups[k + "/" + v].append(i)
    columns = {}
    for name in names:
        data = [r["policies"][name] for r in rows]
        x = {f: np.array([p[f] for p in data], float) for f in fields}
        columns[name] = x
        depths = Counter()
        for p in data:
            depths.update(p["depths"])
        stats = timing([t for p in data for t in p["ms"]], depths)
        stats.update({f: float(np.average(col, weights=weights)) for f, col in x.items()})
        stats["multi_decisions"] = sum(p["multi"] for p in data)
        stats["triggered"] = sum(bool(p["ms"]) for p in data)
        stats["groups"] = {
            group: dict(n=len(idx), **{f: float(np.average(col[idx], weights=weights[idx])) for f, col in x.items()})
            for group, idx in groups.items()
        }
        result["policies"][name] = stats

    comparisons = [(n, control) for n in names[1:] for control in names[:3] if n != control]
    comparisons += [("Rank-D1", "Points-D1"), ("Rank-D2", "Rank-D1"),
                    ("Rank-D2", "Rank-D2-RiichiOnly"), ("Rank-D2", "Rank-D2-NoLeaf")]
    for n, base in comparisons:
        diff = {k: columns[n][k] - columns[base][k] for k in fields}
        paired = {k: interval(col, weights, deals) for k, col in diff.items()}
        if full:
            paired["estimate_error"] = interval(diff["estimated"] + diff["rank"], weights, deals)
            paired["rank_changed"] = int(np.count_nonzero(diff["rank"]))
        result["comparisons"][n + "/" + base] = paired
    for n in names[3:]:
        field = "rank" if full else "net"
        diff = columns[n][field] - columns["Mortal"][field]
        for i in np.argsort(-diff if full else diff)[:3]:
            row = rows[i]
            result["failures"].append(dict(deal=row["deal"], hand=row["hand"], seat=row["seat"],
                                           groups=row["groups"], strategy=n, experiment=row["policies"][n],
                                           control=row["policies"]["Mortal"]))
    return result


def test_summary(rows):
    seeds = [r["seed"] for r in rows]
    blocks = defaultdict(list)
    for row in rows:
        blocks[row["seed"]].append(row)
    if set(blocks) != set(range(181907001, 181907257)):
        raise RuntimeError("独立测试种子不符")
    for block in blocks.values():
        if (sorted(r["hero_seat"] for r in block) != [0, 1, 2, 3]
                or sorted(r["control_rank"] for r in block) != [1, 2, 3, 4]):
            raise RuntimeError("四席轮换或 Mortal 对照不完整")
    if any(len(r["takeover_ms"]) != len(r["depths"]) or
           not 0 <= r["takeover_hands"] <= min(r["hands"], len(r["takeover_ms"])) for r in rows):
        raise RuntimeError("接管次数、耗时与搜索记录不一致")
    pairs = {}
    for field in ("rank", "fourth", "score"):
        def get(row, group, field=field):
            if field == "fourth":
                return int(row[group + "_rank"] == 4)
            return row[group + "_" + field]
        delta = np.array([get(r, "hero") - get(r, "control") for r in rows])
        pairs[field] = interval(delta, np.ones(len(rows)), seeds)
    times = [t for r in rows for t in r["takeover_ms"]]
    summary = summarize(rows)
    triggered = sum(r["takeover_hands"] for r in rows)
    summary["post_riichi"].update(actual_trigger_rate=triggered / summary["hero_hands"],
                                  actual_hands=triggered, actual_decisions=len(times))
    return dict(**summary, paired=pairs, games=len(rows), seeds=len(set(seeds)),
                control_mean_rank=float(np.mean([r["control_rank"] for r in rows])),
                control_score=float(np.mean([r["control_score"] for r in rows])),
                control_fourth=float(np.mean([r["control_rank"] == 4 for r in rows])),
                timing=timing(times, Counter(str(d) for r in rows for d in r["depths"])),
                failures=sorted(rows, key=lambda r: r["control_score"] - r["hero_score"], reverse=True)[:5])


def report(directory: Path):
    setup = json.loads((directory / "manifest.json").read_text())
    phase = setup["phase"]
    if setup["limit"]:
        raise RuntimeError("流程检查数据不能用于正式报告")
    rows = []
    if len(set(setup["jobs"])) != len(setup["jobs"]):
        raise RuntimeError("任务清单存在重复项")
    for key in setup["jobs"]:
        chunk = json.loads((directory / "rows" / f"{key}.json").read_text())
        if not chunk or any(str(row.get("deal", row.get("seed"))) != key for row in chunk):
            raise RuntimeError(f"配对记录与清单不符 {key}")
        if phase != "test":
            if len({row["hand"] for row in chunk}) != len(chunk) or any(
                set(row["policies"]) != set(setup["names"]) for row in chunk
            ):
                raise RuntimeError(f"重复场景或配对策略缺失 {key}")
            if phase == "b":
                selected = setup["selected"][key]
                if len(chunk) != 1 or any(chunk[0][f] != selected[f] for f in
                                          ("hand", "seat", "declarer", "wall_seed", "weight")):
                    raise RuntimeError(f"分层样本与清单不符 {key}")
        rows.extend(chunk)
    if len(rows) != {"a": 27621, "b": 1200, "test": 1024}[phase]:
        raise RuntimeError("未达到正式场次数量")
    result = test_summary(rows) if phase == "test" else validation(rows, setup["names"], phase == "b")
    result.update(phase=phase, model=setup["model"], manifest=digest(directory / "manifest.json"),
                  validation=setup["validation"], strategies=setup["names"])
    save(directory / "report.json", result)
    print(phase, "report", directory / "report.json", flush=True)
    if phase == "b":
        root = directory.parent
        a = json.loads((root / "a/report.json").read_text())
        if a["model"] != setup["model"] or a["validation"] != setup["validation"]:
            raise RuntimeError("两轮验证使用了不同权重或验证集")
        candidates = ["Points-D1", "Rank-D1", "Rank-D2"]
        eligible = [n for n in candidates if a["policies"][n]["p95_ms"] <= 100.]
        if not eligible:
            raise RuntimeError("没有满足延迟目标的主策略")
        winner = min(eligible, key=lambda n: (result["policies"][n]["rank"], a["policies"][n]["p95_ms"]))
        frozen = dict(winner=winner, eligible=eligible, model=setup["model"], config=config(winner, None),
                      protocol=protocol(),
                      reports={p: digest(root / p / "report.json") for p in ("a", "b")})
        path = root / "frozen.json"
        if path.exists() and json.loads(path.read_text()) != frozen:
            raise RuntimeError("已有不同冻结策略，请使用新的实验目录")
        save(path, frozen)
        print("frozen", frozen, flush=True)
