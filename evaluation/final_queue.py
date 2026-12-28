"""按固定顺序运行四种 512 种子阵容，最后运行 128 种子 ECHO 探索。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import strftime

from .lineups import LINEUPS

MAIN_LINEUPS = ("mortal", "top3", "greedy", "mixed")
ECHO_OPTIONS = {
    "point_weight": 0.0,
    "use_risk_calibration": False,
    "use_blocked_call_value": False,
}


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def command_for(args, lineup: str, seeds: int) -> list[str]:
    return [
        sys.executable, "-m", "evaluation.lineups",
        "--policy-loader", "decision.planning:load_echo_factory",
        "--checkpoint", str(args.checkpoint),
        "--policy-options", json.dumps(ECHO_OPTIONS, separators=(",", ":")),
        "--lineup", lineup,
        "--root", str(args.root / lineup),
        "--start", str(args.start),
        "--seeds", str(seeds),
        "--workers", str(args.workers),
        "--device", args.device,
        "--top3", str(args.top3),
        "--top3-actions", str(args.top3_actions),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--start", type=int, default=181916001)
    parser.add_argument("--main-seeds", type=int, default=512)
    parser.add_argument("--echo-seeds", type=int, default=128)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("data/echo-v7-response/planning.json.gz"))
    parser.add_argument("--top3", type=Path, default=Path("data/models/top3-70e11de.pt"))
    parser.add_argument("--top3-actions", type=Path,
                        default=Path("data/models/top3-action.json.gz"))
    parser.add_argument("--forest", type=Path, default=Path("data/echo-v7-response/forest.so"))
    args = parser.parse_args()
    if args.start < 0 or args.main_seeds < 1 or not 1 <= args.echo_seeds <= args.main_seeds:
        parser.error("种子范围无效，ECHO 探索种子数不能超过主矩阵")
    if args.workers < 1:
        parser.error("workers 必须为正数")
    for path in (args.checkpoint, args.top3, args.top3_actions, args.forest):
        if not path.is_file():
            parser.error(f"运行文件不存在 {path}")

    args.root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({
        "CS181_FOREST": str(args.forest.resolve()),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    })
    queue_order = (*MAIN_LINEUPS, "echo")
    status_path = args.root / "queue-status.json"
    status = {"root": str(args.root), "start": args.start, "main_seeds": args.main_seeds,
              "echo_seeds": args.echo_seeds, "order": list(queue_order), "groups": {}}
    save(status_path, status)

    for lineup in queue_order:
        seeds = args.echo_seeds if lineup == "echo" else args.main_seeds
        status["groups"][lineup] = {"state": "running", "started": strftime("%Y-%m-%d %H:%M:%S")}
        save(status_path, status)
        print(f"[{strftime('%H:%M:%S')}] 开始 {lineup}，{seeds} 种子", flush=True)
        try:
            subprocess.run(command_for(args, lineup, seeds), check=True, env=environment)
        except subprocess.CalledProcessError as exc:
            status["groups"][lineup].update({
                "state": "failed", "return_code": exc.returncode,
                "finished": strftime("%Y-%m-%d %H:%M:%S"),
            })
            save(status_path, status)
            raise
        status["groups"][lineup].update({
            "state": "complete", "finished": strftime("%Y-%m-%d %H:%M:%S"),
        })
        save(status_path, status)

    summary = {}
    for lineup in queue_order:
        report_path = args.root / lineup / "report.json"
        report = json.loads(report_path.read_text())
        summary[lineup] = {
            "games_per_policy": report["games_per_policy"],
            "policies": report["policies"],
            "rank_differences": report["rank_differences"],
            "score_differences": report["score_differences"],
        }
    save(args.root / "summary.json", summary)
    status["finished"] = strftime("%Y-%m-%d %H:%M:%S")
    save(status_path, status)
    print(f"[{strftime('%H:%M:%S')}] 队列完成，汇总写入 {args.root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
