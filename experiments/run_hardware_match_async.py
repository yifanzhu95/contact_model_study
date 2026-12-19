#!/usr/bin/env python3
"""Rerun the hardware MPPI experiments in simulation with the async driver.

Reads ``results/mppi_hardware_results.csv`` (one row per contact model x hand
geometry tried on the real LEAP hand) and, for every row, runs
``ContactModelStudy.Drivers.run_episodes_async`` for 30 episodes, twice:

    kamino   the episode is scored in M5 (Kamino) on the eval scene
    self     the episode is scored in the rollout model itself (M1..M6) on the
             eval scene: the planner's own contact model, the eval geometry

Each run is one *cell*. Cells run one after another, never side by side:
the async driver charges each plan's measured wall-clock time as simulated
time, so two cells sharing the GPU would inflate each other's latency. Run it
on an otherwise idle GPU.

Parameters of every run
-----------------------
Taken from the hardware CSV, per row:
    rollout_model    model column (M1, M2, M3, M4, M6)
    hand_acc         hand_geometry column (medium -> med)
    obj_acc          object_geometry column (high)
    task             object_type column (cube -> cube_reorient)
    horizon          horizon_steps column, in control steps
                     (horizon_ms = horizon_steps x 64 ms)

Fixed for every run (the settings of the final sync study, T=0.005 rows):
    eval_sim         M5 (kamino) or the rollout model (self)
    n_episodes       30
    steps            4000 control steps max per episode (stop on success)
    seed             1 (episode k draws its goal and noise from (seed, k), so
                     every cell sees the same 30 goals and noise seeds)
    goal_difficulty  4
    settle           1.0 s
    timestep         0.004 s (eval and rollout), 1 eval step per rollout step
    ctrl_time_step   0.064 s (16 rollout steps per control step)
    n_samples        256
    n_iterations     1
    noise_sigma      0.05
    temperature      0.005
    warm_start       shift (async shift: by the control steps the last solve took)
    control_mode     pos_relative
    cost weights     the task defaults
    graph            CUDA graph capture on
    executor         tape
    latency          measured wall time of each plan (latency_scale 1.0),
                     plan_warmup 2

Output
------
``results/hardware_match_async/`` (``--outdir``):
    <eval>/<model>_<hand>.json, .log   each cell's driver results and log
    <eval>/<model>_<hand>.meta.json    its command and wall time
    results.csv                        one row per finished cell: the hardware
                                       numbers next to the simulated ones

A cell whose .json exists is skipped, so an interrupted run picks up where
it stopped; ``results.csv`` is rebuilt from the .json files after every cell.

Examples::

    python experiments/run_hardware_match_async.py                 # both evals, all 30 cells
    python experiments/run_hardware_match_async.py --eval kamino
    python experiments/run_hardware_match_async.py --dry-run       # print the commands
    python experiments/run_hardware_match_async.py --summarize     # only rebuild results.csv
    python experiments/run_hardware_match_async.py --models M3 --hands high \\
        --n-episodes 1 --steps 30 --outdir /tmp/hw_test            # a quick test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HARDWARE_CSV = REPO_ROOT / "results" / "mppi_hardware_results.csv"
OUTDIR = REPO_ROOT / "results" / "hardware_match_async"

EVAL_MODES = ("kamino", "self")
HAND = {"high": "high", "medium": "med", "med": "med", "low": "low"}
TASK = {"cube": "cube_reorient", "duck": "duck_reorient", "ball": "ball_reorient"}

#: Driver flags shared by every cell (see the module docstring).
FIXED_ARGS = {
    "n-episodes": 30,
    "steps": 4000,
    "seed": 1,
    "goal-difficulty": 4,
    "settle": 1.0,
    "timestep": 0.004,
    "eval-steps-per-rollout-step": 1,
    "ctrl-time-step": 0.064,
    "n-samples": 256,
    "n-iterations": 1,
    "noise-sigma": 0.05,
    "temperature": 0.005,
    "warm-start": "shift",
    "control-mode": "pos_relative",
    "executor": "tape",
    "latency-scale": 1.0,
    "plan-warmup": 2,
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a success rate."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load_cells(path: Path, models, hands) -> list[dict]:
    """Rows of the hardware CSV, filtered by --models / --hands."""
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["hand_acc"] = HAND[r["hand_geometry"]]
    if models:
        rows = [r for r in rows if r["model"] in models]
    if hands:
        rows = [r for r in rows if r["hand_acc"] in hands]
    return rows


def cell_paths(outdir: Path, mode: str, row: dict) -> tuple[Path, Path]:
    stem = outdir / mode / f"{row['model']}_{row['hand_acc']}"
    return stem.with_suffix(".json"), stem.with_suffix(".log")


def command(row: dict, mode: str, results: Path, overrides: dict) -> list[str]:
    eval_sim = "M5" if mode == "kamino" else row["model"]
    args = dict(FIXED_ARGS, **overrides)
    cmd = [sys.executable, "-m", "ContactModelStudy.Drivers.run_episodes_async",
           "--task", TASK[row["object_type"]],
           "--rollout-model", row["model"],
           "--eval-sim", eval_sim,
           "--hand-acc", row["hand_acc"],
           "--obj-acc", row["object_geometry"],
           "--horizon", str(int(row["horizon_steps"]))]
    for k, v in args.items():
        cmd += [f"--{k}", str(v)]
    return cmd + ["--stop-on-success", "--graph", "--no-video", "--no-save-steps",
                  "--results", str(results)]


def summarize(cells: list[dict], outdir: Path) -> Path:
    """Write results.csv: hardware numbers next to each finished cell's."""
    out = outdir / "results.csv"
    fields = ["eval_mode", "eval_sim", "model", "hand_geometry", "object_geometry", "object_type",
              "horizon_steps", "horizon_ms",
              "hw_successes", "hw_trials", "hw_success_rate", "hw_timeouts", "hw_drops",
              "sim_successes", "sim_episodes", "sim_success_rate", "sim_sr_lo95", "sim_sr_hi95",
              "sim_timeouts", "sim_failures", "sim_failed_at_step0", "sim_valid_episodes", "sim_success_rate_valid",
              "sim_mean_steps_to_success",
              "plan_latency_ms_mean", "staleness_ms_mean", "stale_ticks_per_ep", "held_ticks_per_ep",
              "wall_s", "results_json"]
    rows = []
    for mode in EVAL_MODES:
        for r in cells:
            js, _ = cell_paths(outdir, mode, r)
            if not js.exists():
                continue
            d = json.load(open(js))
            eps = [e["summary"] for e in d["episodes"]]
            n = len(eps)
            k = sum(bool(e["success"]) for e in eps)
            lo, hi = wilson(k, n)
            def mean(xs):  # None: an episode with no plans (failed at once) has no latency
                xs = [x for x in xs if x is not None]
                return sum(xs) / len(xs) if xs else math.nan
            sts = [e["steps_to_success"] for e in eps if e["success"]]
            mf = js.with_suffix(".meta.json")
            meta = json.load(open(mf)) if mf.exists() else {}
            rows.append({
                "eval_mode": mode,
                "eval_sim": "M5" if mode == "kamino" else r["model"],
                "model": r["model"], "hand_geometry": r["hand_acc"],
                "object_geometry": r["object_geometry"], "object_type": r["object_type"],
                "horizon_steps": r["horizon_steps"], "horizon_ms": r["horizon_ms"],
                "hw_successes": r["successes"], "hw_trials": r["trials"],
                "hw_success_rate": round(int(r["successes"]) / int(r["trials"]), 4),
                "hw_timeouts": r["timeouts"], "hw_drops": r["drops"],
                "sim_successes": k, "sim_episodes": n,
                "sim_success_rate": round(k / n, 4) if n else math.nan,
                "sim_sr_lo95": round(lo, 4), "sim_sr_hi95": round(hi, 4),
                "sim_timeouts": sum(e["finish_reason"] == "timeout" for e in eps),
                "sim_failures": sum(e["finish_reason"] == "failure" for e in eps),
                # Should be 0: failing before the first control step means the eval
                # sim started the episode broken (e.g. NaN), not that the planner failed.
                "sim_failed_at_step0": (z := sum(e["finish_reason"] == "failure" and e["n_steps"] == 0 for e in eps)),
                # The success rate over the episodes the eval sim started intact.
                "sim_valid_episodes": n - z,
                "sim_success_rate_valid": round(k / (n - z), 4) if n > z else math.nan,
                "sim_mean_steps_to_success": round(mean(sts), 1),
                "plan_latency_ms_mean": round(mean([e["latency_ms_mean"] for e in eps]), 1),
                "staleness_ms_mean": round(mean([e["staleness_ms_mean"] for e in eps]), 1),
                "stale_ticks_per_ep": round(mean([e["stale_ticks"] for e in eps]), 2),
                "held_ticks_per_ep": round(mean([e["held_ticks"] for e in eps]), 2),
                "wall_s": meta.get("wall_s", ""),
                "results_json": str(js.relative_to(REPO_ROOT)) if js.is_relative_to(REPO_ROOT) else str(js),
            })
    outdir.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hardware-csv", type=Path, default=HARDWARE_CSV)
    p.add_argument("--outdir", type=Path, default=OUTDIR)
    p.add_argument("--eval", choices=("both",) + EVAL_MODES, default="both",
                   help="kamino: score in M5; self: score in the rollout model; both: kamino first")
    p.add_argument("--models", nargs="*", help="only these models (e.g. M1 M3)")
    p.add_argument("--hands", nargs="*", choices=("high", "med", "low"), help="only these hand geometries")
    p.add_argument("--n-episodes", type=int, help="override the 30 episodes (for tests)")
    p.add_argument("--steps", type=int, help="override the 4000 max steps (for tests)")
    p.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    p.add_argument("--summarize", action="store_true", help="only rebuild results.csv")
    a = p.parse_args()

    cells = load_cells(a.hardware_csv, a.models, a.hands)
    modes = EVAL_MODES if a.eval == "both" else (a.eval,)
    overrides = {k: v for k, v in (("n-episodes", a.n_episodes), ("steps", a.steps)) if v is not None}
    if a.summarize:
        print(summarize(cells, a.outdir))
        return

    todo = [(m, r) for m in modes for r in cells]
    for i, (mode, r) in enumerate(todo):
        js, log = cell_paths(a.outdir, mode, r)
        name = f"[{i + 1}/{len(todo)}] {mode} {r['model']} {r['hand_acc']} H={r['horizon_steps']}"
        cmd = command(r, mode, js, overrides)
        if a.dry_run:
            print(name, "\n   ", " ".join(cmd))
            continue
        if js.exists():
            print(f"{name}: done already, skipping", flush=True)
            continue
        js.parent.mkdir(parents=True, exist_ok=True)
        print(f"{name}: start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        t0 = time.time()
        with open(log, "w") as f:
            rc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        wall = time.time() - t0
        if rc != 0 or not js.exists():
            print(f"{name}: FAILED (exit {rc}) after {wall:.0f} s, see {log}", flush=True)
            continue
        json.dump({"wall_s": round(wall, 1), "eval_mode": mode, "command": cmd},
                  open(js.with_suffix(".meta.json"), "w"), indent=1)
        d = json.load(open(js))
        sr = d.get("success_rate")
        print(f"{name}: SR {sr:.0%} ({d.get('n_success')}/{d.get('n_episodes')}), {wall / 60:.1f} min", flush=True)
        summarize(cells, a.outdir)
    if not a.dry_run:
        print("results", summarize(cells, a.outdir), flush=True)
        print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
