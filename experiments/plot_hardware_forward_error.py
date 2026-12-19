#!/usr/bin/env python3
"""One-step forward error of every contact model and hand geometry against real LEAP-hand data.

For each logged hardware control step k the script starts every model's
simulator at the measured state ``(q_k, q_dot_k)``, holds the joint target the
hand was sent (``u_k``) for one control step (16 x 4 ms = 64 ms, what the
planner assumes), and compares the predicted cube state with the next
measured one, ``(q_{k+1}, q_dot_{k+1})``. It also times that forward step.

Five panels, one cluster per model (M1-M6), one bar per hand accuracy, each
bar a mean with its 95% CI:

    forward position error      |p_hat - p|                         mm
    forward velocity error      |v_hat - v|                         m/s
    forward orientation error   2 acos |<q_hat, q>|                 deg
    angular velocity error      |w_hat - w|                         rad/s
    forward step time           wall time of the 16-step prediction  ms

A dashed line on each accuracy panel is the no-motion baseline: predicting
that the cube stays exactly as it was, ``(q_{k+1}, q_dot_{k+1}) = (q_k, q_dot_k)``.

Sampling: every episode contributes the same number of transitions
(``--samples-per-episode``), evenly strided over its whole length, so the
long success episode does not outweigh the short drop.

Caveats:
    * Cube scenes only exist with ``obj_acc=high``; only the hand geometry varies.
    * The repo's rollout scenes are used, not the hardware controller's
      calibrated hand XML and friction overrides (not in this repo).
    * Step times are this machine's GPU wall time for one world, not planner times.
    * The measured cube pose often sits several mm inside the hand geometry
      (pose-estimate error and the uncalibrated scene). Every model pushes the
      cube back out in the first step, which inflates its error relative to the
      no-motion baseline. ``penetration_mm`` in samples.csv records the depth
      per sample, for filtering.
    * Samples from one episode are correlated; the t-interval over pooled
      samples treats them as independent, so it understates the uncertainty.

Run in the ``contact_comfree2`` env (all of M1-M6 import there)::

    python experiments/plot_hardware_forward_error.py
    python experiments/plot_hardware_forward_error.py --models M1 --hands high \\
        --samples-per-episode 3 --outdir /tmp/hwfe            # quick check
    python experiments/plot_hardware_forward_error.py --plot-only   # replot from samples.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_sr_by_task_model import GRID, MUTED, TEXT  # noqa: E402

DEFAULT_ZIP = REPO_ROOT / "results" / "M1_high_four_distinct_rotations_episode_logs.zip"
DEFAULT_OUT = REPO_ROOT / "results" / "hardware_forward_error"
MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]
HANDS = ["high", "med", "low"]
# Hand accuracy is ordinal: one blue ramp, light (high) -> dark (low), as in plot_sr_by_geom_acc.py.
HAND_RAMP = {"high": "#86b6ef", "med": "#2a78d6", "low": "#104281"}
BASELINE = "#52514e"
TIMESTEP = 0.004
CTRL_DT = 0.064

# (column, panel title, unit)
METRICS = [
    ("pos_err_mm", "Forward position error", "mm"),
    ("vel_err_mps", "Forward velocity error", "m/s"),
    ("ori_err_deg", "Forward orientation error", "deg"),
    ("angvel_err_radps", "Angular velocity error", "rad/s"),
    ("step_ms", "Forward step time", "ms"),
]
ERROR_COLS = [m[0] for m in METRICS[:4]]
SAMPLE_FIELDS = (["model", "hand", "episode", "outcome", "step", "n_sim_steps"] + [m[0] for m in METRICS]
                 + ["penetration_mm"])


# -- metrics -------------------------------------------------------------------
def quaternionGeodesic(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Shortest rotation angle between wxyz quaternions, radians (q and -q are equal)."""
    q_a = np.asarray(q_a, dtype=float) / np.linalg.norm(q_a)
    q_b = np.asarray(q_b, dtype=float) / np.linalg.norm(q_b)
    return 2.0 * math.acos(float(np.clip(abs(np.dot(q_a, q_b)), 0.0, 1.0)))


def _selfCheck() -> None:
    q = np.array([0.9238795325, 0.0, 0.3826834324, 0.0])
    assert quaternionGeodesic(q, -q) < 1e-12, "quaternion metric not invariant to q -> -q"
    q90 = np.array([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])
    assert abs(quaternionGeodesic(np.array([1.0, 0, 0, 0]), q90) - math.pi / 2) < 1e-10


def objectErrors(q_hat, qd_hat, q, qd, oq: int, ov: int) -> dict:
    """Cube errors of a prediction against the measured state."""
    return {
        "pos_err_mm": 1e3 * float(np.linalg.norm(q_hat[oq:oq + 3] - q[oq:oq + 3])),
        "vel_err_mps": float(np.linalg.norm(qd_hat[ov:ov + 3] - qd[ov:ov + 3])),
        "ori_err_deg": math.degrees(quaternionGeodesic(q_hat[oq + 3:oq + 7], q[oq + 3:oq + 7])),
        "angvel_err_radps": float(np.linalg.norm(qd_hat[ov + 3:ov + 6] - qd[ov + 3:ov + 6])),
    }


def meanCI(x) -> tuple[float, float, int]:
    """Mean and 95% t-interval half-width of the finite values of ``x``."""
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return float(x[0]), float("nan"), 1
    try:
        from scipy.stats import t
        crit = float(t.ppf(0.975, n - 1))
    except ImportError:
        crit = 1.96
    return float(x.mean()), crit * float(x.std(ddof=1)) / math.sqrt(n), n


# -- hardware logs -------------------------------------------------------------
def loadEpisodes(zip_path: Path, folders: list[str] | None) -> list[dict]:
    """Read each episode's per-step state, target and timing straight from the zip."""
    with zipfile.ZipFile(zip_path) as z:
        manifest = json.loads(z.read("manifest.json"))
        out = []
        for ep in manifest["episodes"]:
            if folders and ep["folder"] not in folders:
                continue
            ctrl = json.loads(z.read(f"{ep['folder']}/controller.json"))
            rec = ctrl["episodes"][0]
            steps = rec["steps"]
            if len(steps) != ep["steps"]:
                raise ValueError(f"{ep['folder']}: {len(steps)} steps logged, manifest says {ep['steps']}")
            out.append(dict(
                folder=ep["folder"], outcome=ep["outcome"],
                q=np.array([s["q"] for s in steps], dtype=float),
                qd=np.array([s["q_dot"] for s in steps], dtype=float),
                u=np.array([s["u"] for s in steps], dtype=float),
                elapsed=np.array([s["elapsed_s"] for s in steps], dtype=float),
                plan_s=np.array([s["planning_time"] for s in steps], dtype=float),
                hw_model=manifest.get("model"), hw_hand=manifest.get("hand_accuracy"),
            ))
    if folders:
        missing = set(folders) - {e["folder"] for e in out}
        if missing:
            raise ValueError(f"episodes not in the zip: {sorted(missing)}")
    return out


def sampleIndices(n_steps: int, n_samples: int) -> np.ndarray:
    """``n_samples`` steps evenly strided over 0..n_steps-2 (each has a next state)."""
    last = n_steps - 2
    if n_samples > last + 1:
        raise ValueError(f"asked for {n_samples} samples from an episode with {last + 1} transitions")
    idx = np.unique(np.round(np.linspace(0, last, n_samples)).astype(int))
    assert len(idx) == n_samples
    return idx


def simSteps(ep: dict, k: int, dt_mode: str) -> int:
    if dt_mode == "planner":
        return int(round(CTRL_DT / TIMESTEP))
    return max(1, int(round((ep["elapsed"][k + 1] - ep["elapsed"][k]) / TIMESTEP)))


# -- simulation ----------------------------------------------------------------
def buildSim(model: str, hand: str):
    """One-world simulator of ``model`` on the cube rollout scene with ``hand`` geometry."""
    from ContactModelStudy.Drivers.run_episodes import buildTasks, parseArgs, rolloutSimOverrides
    from ContactModelStudy.Simulators.SingleWorld import SingleWorld
    from ContactModelStudy.Utils.ContactModelPresets import GetContactModelSim

    args = parseArgs(["--task", "cube_reorient", "--hand-acc", hand, "--obj-acc", "high",
                      "--rollout-model", model, "--timestep", str(TIMESTEP),
                      "--ctrl-time-step", str(CTRL_DT), "--horizon", "1",
                      "--no-video", "--no-results"])
    task, _ = buildTasks(args)
    vec = GetContactModelSim(model, task.getModelPath(), N=1, task=task,
                             **rolloutSimOverrides(args, task))
    return SingleWorld(vec), task.getModelPath()


def objectAddresses(mjm) -> tuple[int, int]:
    """qpos and qvel address of the scene's one free joint (the cube)."""
    import mujoco
    free = [j for j in range(mjm.njnt) if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free) != 1:
        raise ValueError(f"expected one free joint, found {len(free)}")
    return int(mjm.jnt_qposadr[free[0]]), int(mjm.jnt_dofadr[free[0]])


def penetrationMm(mjm, mjd, q) -> float:
    """Deepest contact penetration of the measured state on this scene, mm (0 if none)."""
    import mujoco
    mjd.qpos[:] = q
    mujoco.mj_forward(mjm, mjd)
    dists = [mjd.contact[i].dist for i in range(mjd.ncon)]
    return max(0.0, -1e3 * min(dists)) if dists else 0.0


def _clearWarmStart(sim) -> None:
    ws = getattr(getattr(sim.inner, "d", None), "qacc_warmstart", None)
    if ws is not None:
        ws.zero_()


def runCell(model: str, hand: str, episodes: list[dict], samples: dict, args) -> list[dict]:
    import mujoco
    import warp as wp

    sim, xml = buildSim(model, hand)
    try:
        mjm = mujoco.MjModel.from_xml_path(xml)
        mjd = mujoco.MjData(mjm)
        oq, ov = objectAddresses(mjm)
        nq, nv = episodes[0]["q"].shape[1], episodes[0]["qd"].shape[1]
        if (sim.nq, sim.nv, sim.nu) != (nq, nv, episodes[0]["u"].shape[1]):
            raise ValueError(f"sim dims {(sim.nq, sim.nv, sim.nu)} != logged "
                             f"{(nq, nv, episodes[0]['u'].shape[1])}")
        # Untimed warm-up: compiles kernels and captures the CUDA graphs.
        ep0 = episodes[0]
        for _ in range(args.timing_warmup):
            sim.SetState(ep0["q"][0], ep0["qd"][0])
            sim.SetControl(ep0["u"][0])
            sim.Step(simSteps(ep0, 0, args.dt_mode))
        wp.synchronize()

        rows = []
        for ep in episodes:
            for k in samples[ep["folder"]]:
                n = simSteps(ep, k, args.dt_mode)
                _clearWarmStart(sim)
                sim.SetState(ep["q"][k], ep["qd"][k])
                sim.SetControl(ep["u"][k])
                wp.synchronize()
                t0 = time.perf_counter()
                sim.Step(n)
                wp.synchronize()
                step_ms = 1e3 * (time.perf_counter() - t0)
                q_hat, qd_hat = sim.GetState()
                row = dict(model=model, hand=hand, episode=ep["folder"], outcome=ep["outcome"],
                           step=int(k), n_sim_steps=n, step_ms=step_ms,
                           penetration_mm=penetrationMm(mjm, mjd, ep["q"][k]))
                if np.isfinite(q_hat).all() and np.isfinite(qd_hat).all():
                    row.update(objectErrors(q_hat, qd_hat, ep["q"][k + 1], ep["qd"][k + 1], oq, ov))
                else:
                    print(f"  {model}/{hand} {ep['folder']} step {k}: non-finite prediction, "
                          "errors left blank", flush=True)
                    row.update({c: float("nan") for c in ERROR_COLS})
                rows.append(row)
        return rows
    finally:
        sim.Close()


def baselineRows(episodes: list[dict], samples: dict) -> list[dict]:
    """No-motion prediction: the cube stays where it was, with the same velocity."""
    nh =episodes[0]["u"].shape[1]  # hand joints precede the cube in both q and q_dot
    rows = []
    for ep in episodes:
        for k in samples[ep["folder"]]:
            rows.append(objectErrors(ep["q"][k], ep["qd"][k], ep["q"][k + 1], ep["qd"][k + 1], nh, nh))
    return rows


# -- io ------------------------------------------------------------------------
def writeSamples(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SAMPLE_FIELDS)
        w.writeheader()
        w.writerows(rows)


def readSamples(path: Path) -> list[dict]:
    rows = []
    for r in csv.DictReader(path.open()):
        for c in ["step", "n_sim_steps"]:
            r[c] = int(r[c])
        for c in [m[0] for m in METRICS] + ["penetration_mm"]:
            r[c] = float(r[c]) if r[c] not in ("", "nan") else float("nan")
        rows.append(r)
    return rows


def summarize(rows: list[dict], baseline: list[dict]) -> list[dict]:
    out = []
    cells = sorted({(r["model"], r["hand"]) for r in rows},
                   key=lambda c: (MODELS.index(c[0]) if c[0] in MODELS else 99, HANDS.index(c[1])))
    for model, hand in cells:
        sel = [r for r in rows if r["model"] == model and r["hand"] == hand]
        for col, _, unit in METRICS:
            mean, ci, n = meanCI([r[col] for r in sel])
            out.append(dict(model=model, hand=hand, metric=col, unit=unit, mean=mean, ci95=ci, n=n))
    for col, _, unit in METRICS[:4]:
        mean, ci, n = meanCI([r[col] for r in baseline])
        out.append(dict(model="no_motion", hand="", metric=col, unit=unit, mean=mean, ci95=ci, n=n))
    return out


def writeSummary(summary: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        f.write("# mean and 95% t-interval half-width over pooled samples; samples within an "
                "episode are correlated, so the interval understates the uncertainty\n")
        w = csv.DictWriter(f, fieldnames=["model", "hand", "metric", "unit", "mean", "ci95", "n"])
        w.writeheader()
        w.writerows(summary)


# -- plot ----------------------------------------------------------------------
def plot(summary: list[dict], out_base: Path, n_per_ep: int, n_eps: int, hw_plan_ms: float | None) -> None:
    by = {(s["model"], s["hand"], s["metric"]): s for s in summary}
    models = [m for m in MODELS if any(s["model"] == m for s in summary)]
    hands = [h for h in HANDS if any(s["hand"] == h for s in summary)]
    width = 0.8 / max(len(hands), 1)

    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.6 * len(METRICS), 4.2))
    for ax, (col, title, unit) in zip(axes, METRICS):
        for hi, hand in enumerate(hands):
            xs, ys, es = [], [], []
            for mi, model in enumerate(models):
                s = by.get((model, hand, col))
                if s is None or not np.isfinite(s["mean"]):
                    continue
                xs.append(mi + (hi - (len(hands) - 1) / 2) * width)
                ys.append(s["mean"])
                es.append(s["ci95"] if np.isfinite(s["ci95"]) else 0.0)
            ax.bar(xs, ys, width * 0.88, color=HAND_RAMP[hand], label=f"{hand} hand", zorder=2)
            ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor="#444444", capsize=2, lw=1.0, zorder=3)
        base = by.get(("no_motion", "", col))
        if base is not None:
            ax.axhline(base["mean"], color=BASELINE, ls="--", lw=1.2, zorder=4,
                       label="no-motion baseline")
        if col == "step_ms" and hw_plan_ms is not None:
            ax.axhline(hw_plan_ms, color=BASELINE, ls=":", lw=1.2, zorder=4,
                       label="hardware M1 plan time")
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
        ax.set_ylabel(unit, color=MUTED)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models)
        ax.tick_params(axis="both", length=0, colors=TEXT)
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)

    handles, labels = {}, {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, 1.02), labelcolor=TEXT)
    fig.text(0.5, -0.02, f"One-step (64 ms) prediction from measured hardware state, "
             f"{n_per_ep} strided samples x {n_eps} episodes per bar; error bars are 95% CIs.",
             ha="center", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(out_base.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def printTable(summary: list[dict]) -> None:
    by = {(s["model"], s["hand"], s["metric"]): s for s in summary}
    cells = [(s["model"], s["hand"]) for s in summary if s["metric"] == METRICS[0][0]]
    head = "  ".join(f"{t[:18]:>20s}" for _, t, _ in METRICS)
    print(f"\n{'model':>9s} {'hand':>5s} {'n':>4s}  {head}")
    for model, hand in cells:
        vals = []
        for col, _, unit in METRICS:
            s = by.get((model, hand, col))
            vals.append(f"{s['mean']:9.3g} ±{s['ci95']:7.2g} {unit:>3s}" if s else f"{'-':>20s}")
        n = by[(model, hand, METRICS[0][0])]["n"]
        print(f"{model:>9s} {hand:>5s} {n:4d}  " + "  ".join(f"{v:>20s}" for v in vals))


# -- main ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="hardware episode-log zip")
    ap.add_argument("--episodes", nargs="+", default=None, metavar="FOLDER",
                    help="episode folders to use (default: every episode in the manifest)")
    ap.add_argument("--samples-per-episode", type=int, default=40,
                    help="transitions per episode, evenly strided; the same for every episode")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--hands", nargs="+", default=HANDS, choices=HANDS)
    ap.add_argument("--dt-mode", choices=["planner", "measured"], default="planner",
                    help="planner: hold u_k for 64 ms (16 x 4 ms); measured: the logged gap "
                         "between steps k and k+1, rounded to 4 ms steps")
    ap.add_argument("--timing-warmup", type=int, default=3,
                    help="untimed forward steps per cell before timing")
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--plot-only", action="store_true", help="replot from OUTDIR/samples.csv")
    args = ap.parse_args()
    _selfCheck()

    args.outdir.mkdir(parents=True, exist_ok=True)
    samples_csv = args.outdir / "samples.csv"

    episodes = loadEpisodes(args.zip, args.episodes)
    samples = {ep["folder"]: sampleIndices(len(ep["q"]), args.samples_per_episode) for ep in episodes}
    for ep in episodes:
        idx = samples[ep["folder"]]
        print(f"{ep['folder']:28s} {ep['outcome']:8s} {len(ep['q']):4d} steps -> "
              f"{len(idx)} samples, stride ~{np.diff(idx).mean() if len(idx) > 1 else 0:.1f}")
    hw_plan_ms = 1e3 * float(np.mean(np.concatenate(
        [ep["plan_s"][samples[ep["folder"]]] for ep in episodes])))
    print(f"hardware {episodes[0]['hw_model']}-{episodes[0]['hw_hand']} mean plan time at the "
          f"sampled steps: {hw_plan_ms:.1f} ms")

    if args.plot_only:
        rows = readSamples(samples_csv)
    else:
        rows = []
        for model in args.models:
            for hand in args.hands:
                print(f"\n{model} / {hand} hand ...", flush=True)
                t0 = time.time()
                try:
                    cell = runCell(model, hand, episodes, samples, args)
                except Exception:  # noqa: BLE001 - one bad cell must not stop the others
                    traceback.print_exc()
                    print(f"  {model}/{hand}: FAILED, skipped", flush=True)
                    continue
                rows.extend(cell)
                writeSamples(rows, samples_csv)  # keep what is done if a later cell crashes
                print(f"  {len(cell)} samples in {time.time() - t0:.1f} s", flush=True)

    baseline = baselineRows(episodes, samples)
    summary = summarize(rows, baseline)
    writeSummary(summary, args.outdir / "summary.csv")
    printTable(summary)
    out = args.outdir / "hardware_forward_error"
    plot(summary, out, args.samples_per_episode, len(episodes), hw_plan_ms)
    print(f"\nwrote {samples_csv}, {args.outdir / 'summary.csv'}, {out}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
