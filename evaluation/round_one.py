"""第一轮配对实验。按半庄或种子原子保存，完整分区全部成功后才生成正式报告。"""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from Mortal.mortal import MortalTeacher
from decision.hanchan import ranks
from decision.model import PlanningModel
from replay.settlement import start_table
from replay.takeover import scenarios
from replay.validation import load_validation
from .batched import Client, parallel
from .continuation import compare, config, POLICIES, strategy
from .mortal_duel import paired_game


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def protocol():
    root = Path(__file__).resolve().parents[1]
    sources = [p for d in ("decision", "simulator", "riichi") for p in (root / d).glob("*.py")]
    sources.extend(root / f for f in ("Mortal/mortal.py", "evaluation/batched.py",
                                      "evaluation/continuation.py", "evaluation/mortal_duel.py",
                                      "decision/forest.cpp", "replay/takeover.py"))
    return dict(strategies=[config(name, None) for name in POLICIES],
                sources={str(p.relative_to(root)): digest(p) for p in sorted(sources)},
                mortal=digest(root / "Mortal/Mortal-S42/weights/s42-inference.pth"))


def strata(games, size):
    """按接管时的局次和顺位分配名额，稀有分层优先，逐层排除已选半庄。"""
    rng = random.Random(181)
    groups = defaultdict(list)
    for g, items in games:
        starts = [start_table(json.loads(line)) for line in g.events.splitlines() if "start_kyoku" in line]
        for item in items:
            t = starts[item["hand"]]
            scores = list(t.scores)
            scores[item["declarer"]] -= 1000
            key = (min(8, t.kyoku), ranks(scores)[item["seat"]])
            groups[key].append((g.deal, item))
    count = sum(map(len, groups.values()))
    if size > len(games) or size < len(groups):
        raise ValueError("请确保抽样数覆盖分层且不大于独立半庄数")
    quotas = {k: max(1, round(size * len(v) / count)) for k, v in groups.items()}
    while sum(quotas.values()) != size:
        sign = 1 if sum(quotas.values()) < size else -1
        key = max((k for k, n in quotas.items() if n + sign >= 1),
                  key=lambda k: sign * (size * len(groups[k]) / count - quotas[k]))
        quotas[key] += sign
    result = {}
    for k in sorted(groups, key=lambda k: len(groups[k])):
        choices = groups[k]
        rng.shuffle(choices)
        remaining = quotas[k]
        for deal, item in choices:
            if deal in result:
                continue
            result[deal] = dict(**item, weight=len(choices) / quotas[k], stratum=list(k))
            remaining -= 1
            if not remaining:
                break
        if remaining:
            raise ValueError(f"分层不足 {k}")
    return result


def initialize(endpoints, checkpoint, output, phase, names, selected):
    global MODEL, TEACHER, OUT, PHASE, NAMES, SELECTED
    TEACHER = MortalTeacher()
    TEACHER._engine = Client(endpoints.get())
    MODEL = PlanningModel.load(checkpoint)
    if MODEL.leaf is None:
        raise ValueError("第一轮实验需要含事件和两种叶子模型的 v2 权重")
    OUT, PHASE, NAMES, SELECTED = output, phase, names, selected


def run(job):
    key, game, starts, seed = job
    try:
        if PHASE == "test":
            result = paired_game(TEACHER, seed, lambda: strategy(NAMES[-1], MODEL))
        else:
            result = []
            for scenario in scenarios(game, seed, Counter()):
                if scenario.descriptor() not in starts:
                    raise RuntimeError("场景与冻结清单不符")
                if PHASE == "b" and scenario.index != SELECTED[key]["hand"]:
                    continue
                row = compare(scenario, NAMES, MODEL, TEACHER, PHASE == "b")
                row.update(deal=key, weight=SELECTED[key]["weight"] if PHASE == "b" else 1)
                result.append(row)
            if len(result) != (1 if PHASE == "b" else len(starts)):
                raise RuntimeError("缺少冻结场景")
        save(OUT / f"{key}.json", result)
        return len(result)
    except Exception as exc:
        raise RuntimeError(f"配对实验失败 {key}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["a", "b", "test"])
    parser.add_argument("--model", type=Path, default=Path("data/r1-fit/planning.json.gz"))
    parser.add_argument("--validation", type=Path, default=Path("data/validation/houou-4800.jsonl.gz"))
    parser.add_argument("--root", type=Path, default=Path("data/round-one"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--limit", type=int, help="仅做流程检查，不能用于正式冻结")
    args = parser.parse_args()
    phase, root = args.phase, args.root
    directory = root / phase
    out = directory / "rows"
    out.mkdir(exist_ok=True, parents=True)
    model = digest(args.model)
    names, selected = POLICIES, {}
    if phase == "test":
        frozen = json.loads((root / "frozen.json").read_text())
        if model != frozen["model"]:
            raise RuntimeError("权重与冻结记录不符")
        if frozen["config"] != config(frozen["winner"], None) or frozen["protocol"] != protocol():
            raise RuntimeError("决策配置或源文件与冻结记录不符")
        for p, expected in frozen["reports"].items():
            if digest(root / p / "report.json") != expected:
                raise RuntimeError("冻结后验证报告有变更")
        names = ("Mortal", frozen["winner"])
        jobs = [(str(seed), None, None, seed) for seed in range(181907001, 181907257)]
    else:
        header, games = load_validation(args.validation)
        if not args.limit and header.get("seed") != 181:
            parser.error("冻结清单使用的场景种子不匹配")
        if not args.limit and (len(games) != 4800 or header["counts"]["scenarios"] != 27621):
            parser.error("正式实验要求冻结的 4,800 场策略验证集")
        if not args.limit:
            deals = Path(__file__).resolve().parents[1] / "docs/round-one/validation.txt"
            if [g.deal for g, _ in games] != deals.read_text().splitlines():
                parser.error("验证集配牌指纹或顺序与首轮冻结清单不同")
        if phase == "b":
            selected = strata(games, 1200)
            games = [(g, items) for g, items in games if g.deal in selected]
        jobs = [(g.deal, g, items, header["seed"]) for g, items in games]
    if args.limit:
        jobs = jobs[:args.limit]
    if not jobs or args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("任务数与并行度须为正")
    setup = dict(model=model, phase=phase, names=list(names), selected=selected,
                 workers=args.workers, device=args.device, limit=args.limit,
                 validation=digest(args.validation) if phase != "test" else None,
                 jobs=[j[0] for j in jobs])
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != setup:
        parser.error("缓存配置不一致")
    save(manifest, setup)
    lock = root / "protocol.json"
    version = protocol()
    if lock.exists() and json.loads(lock.read_text()) != version:
        parser.error("决策代码已变化，请使用独立实验目录")
    save(lock, version)
    todo = [job for job in jobs if not (out / f"{job[0]}.json").exists()]
    start = monotonic()
    print(phase, "remaining", len(todo), flush=True)
    if todo:
        counts = 0
        for i, n in enumerate(parallel(todo, run, initialize, (args.model, out, phase, names, selected),
                                       args.workers, args.device), 1):
            counts += n
            if i <= 3 or i % 20 == 0 or i == len(todo):
                print(phase, i, "/", len(todo), counts, "pairs", round(monotonic() - start, 2), "s", flush=True)
    if not args.limit:
        from .reports import report
        report(directory)


if __name__ == "__main__":
    main()
