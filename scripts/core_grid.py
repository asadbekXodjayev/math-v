"""
Core grid after G3 (RESEARCH_DESIGN.md §8): 36 runs in the pre-registered order
C-tok -> C-dec -> C-arch -> C-af -> C-data -> C-dtok. Every run trains for S steps with the LR in its arm
config (P3), seeds 0-2, then gets the full eval. REF at N = 128K is not here: its runs are P4's.

A run with final.pt and a complete eval.json is skipped, and an interrupted one resumes from its checkpoint,
so the grid can be relaunched at any time. A failed run is retried (it resumes); if it keeps failing the grid
stops rather than skipping ahead.

    --stop-by HH:MM  start no run (or retry) projected to end after the next HH:MM, using the G3 cost
                     projection per arm plus a 10% margin. A run already going is never stopped.
    --dry-run        print the plan and the projected end of every remaining run, then exit

Usage (from mathvis-model/):
    .venv/Scripts/python.exe -B scripts/core_grid.py [--stop-by 07:00] [--dry-run]
"""

import argparse
import json
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pilot_report
import pilots

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SEEDS = (0, 1, 2)
N_FULL = 128_000
# (stage, arm, N values), in run order. Within a stage each arm finishes its three seeds before the next arm.
STAGES = [("C-tok", "bpe_num", (N_FULL,)), ("C-tok", "char", (N_FULL,)),
          ("C-dec", "dec_db", (N_FULL,)), ("C-dec", "dec_bd", (N_FULL,)),
          ("C-arch", "learned", (N_FULL,)), ("C-arch", "none", (N_FULL,)), ("C-arch", "gelu", (N_FULL,)),
          ("C-af", "answer_first", (N_FULL,)),
          ("C-data", "ref", (2_000, 8_000, 32_000)),
          ("C-dtok", "bpe_num", (8_000,))]
TRIES = 3
RETRY_WAIT_S = 60
MARGIN = 1.1


@dataclass(frozen=True)
class Run:
    stage: str
    arm: str
    seed: int
    n: int
    steps: int

    @property
    def exp(self) -> str:   # scripts/train.py's default exp_id, so REF's P4 runs pair by name
        return f"{self.arm}-s{self.seed}-n{self.n}-st{self.steps}"


def plan(S: int) -> list[Run]:
    return [Run(stage, arm, seed, n, S) for stage, arm, ns in STAGES for n in ns for seed in SEEDS]


def command(run: Run) -> list[str]:
    return [pilots.PY, "-B", "scripts/train.py", "--config", f"configs/arms/{run.arm}.yaml", "--seed", str(run.seed),
            "--steps", str(run.steps), "--n-train", str(run.n), "--exp-id", run.exp, "--then-eval"]


def done(run_dir: Path) -> bool:
    if not (run_dir / "final.pt").exists():
        return False
    try:   # eval.json is written in one go at the end of eval_run, but a stop mid-write leaves half a file
        return json.loads((run_dir / "eval.json").read_text(encoding="utf-8")).get("primary_endpoint") is not None
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def next_time(hhmm: str, now: datetime) -> datetime:
    h, m = map(int, hhmm.split(":"))
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return t if t > now else t + timedelta(days=1)


def run_grid(runs: list[Run], minutes: dict[str, float], stop_by: datetime | None, now=datetime.now) -> list[Run]:
    """Trains and evaluates every unfinished run in order; returns the runs left when it stopped for stop_by."""
    todo = [r for r in runs if not done(RUNS / r.exp)]
    print(f"[{now():%Y-%m-%d %H:%M}] {len(runs) - len(todo)} of {len(runs)} runs done, {len(todo)} to run", flush=True)
    for i, run in enumerate(todo):
        for attempt in range(1, TRIES + 1):
            need = timedelta(minutes=MARGIN * minutes[run.arm])
            if stop_by and now() + need > stop_by:
                if attempt > 1:   # never let a crashing run pass for a scheduled stop
                    raise RuntimeError(f"{run.exp} failed and stop-by {stop_by:%H:%M} leaves no time for a retry")
                print(f"[{now():%Y-%m-%d %H:%M}] stopping before {run.exp}: it needs ~{need.seconds // 60} min and "
                      f"would end after {stop_by:%Y-%m-%d %H:%M}. {len(todo) - i} runs left.", flush=True)
                return todo[i:]
            print(f"\n===== [{now():%Y-%m-%d %H:%M}] {run.stage} {run.exp} (attempt {attempt}) =====", flush=True)
            try:
                pilots.sh(command(run))
                break
            except subprocess.CalledProcessError as e:
                print(f"[{now():%Y-%m-%d %H:%M}] {run.exp} failed with exit code {e.returncode}", flush=True)
                if attempt == TRIES:
                    raise
                time.sleep(RETRY_WAIT_S)
        if not done(RUNS / run.exp):
            raise RuntimeError(f"{run.exp} exited cleanly but has no final.pt with a complete eval.json")
    print(f"[{now():%Y-%m-%d %H:%M}] core grid complete", flush=True)
    return []


def inputs() -> tuple[int, dict[str, float]]:
    """S, and the projected minutes (train + eval) of one run per arm, from the pilot artifacts."""
    names = ("p0_report.json", "p3_lr_sweep.json", "p4_seed_variance.json")
    artifacts = [pilot_report.load(name) for name in names]
    missing = [name for name, a in zip(names, artifacts) if a is None]
    if missing:
        raise SystemExit(f"missing pilot artifacts in research/artifacts/: {', '.join(missing)}")
    projected, S = pilot_report.projection(*artifacts), pilots.budget()
    if projected["S"] != S:   # the grid trains at P2's S; its costs and REF's paired runs come from P4's
        raise SystemExit(f"S differs between p2_budget.json ({S}) and p4_seed_variance.json ({projected['S']})")
    return S, {arm: train + ev for arm, (train, ev) in projected["minutes"].items()}


def dry_run(runs: list[Run], minutes: dict[str, float], stop_by: datetime | None, now: datetime) -> list[str]:
    """What run_grid would do from `now`, with the same margin and the same stop-by rule."""
    lines, t, stopped = [], now, False
    for r in runs:
        if done(RUNS / r.exp):
            lines.append(f"{r.stage:7} {r.exp:32} done")
            continue
        need = timedelta(minutes=MARGIN * minutes[r.arm])
        if stop_by and not stopped and t + need > stop_by:
            lines.append(f"----- stop-by {stop_by:%a %H:%M}: the runs below wait for the next launch -----")
            stopped = True
        t += need
        lines.append(f"{r.stage:7} {r.exp:32} ~{need.seconds // 60} min" + ("" if stopped else f", ends ~{t:%a %H:%M}"))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stop-by", help="HH:MM")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    S, minutes = inputs()
    runs = plan(S)
    stop_by = next_time(args.stop_by, datetime.now()) if args.stop_by else None
    if args.dry_run:
        print("\n".join(dry_run(runs, minutes, stop_by, datetime.now())))
        return
    left = run_grid(runs, minutes, stop_by)
    if left:
        print(f"to continue: {len(left)} runs from {left[0].exp}; relaunch this script", flush=True)


if __name__ == "__main__":
    main()
