#!/usr/bin/env python3
"""Paper figures from the tables in ``paper_res``, written as PDFs to ``paper_res/plots``.

Model names (codebase -> paper)
-------------------------------
Every input table names the models as the codebase does (``ContactModelPresets.py``): M1-M6, with M5 the
eval simulator (Kamino). This holds for final_results.csv, sweep_results.csv, the period-sweep summaries,
mppi_hardware_results.csv and mppi_async_results.csv. (The one exception is the RL coverage table from
figure_sources_v1, which already uses paper IDs; CODE_FROM_PAPER maps it back.) The paper orders the models by decreasing accuracy
and renames them, and every figure here uses the paper's names:

    codebase  simulator            paper
    M5        Kamino               M0  Kamino       (the eval simulator)
    M1        MuJoCo, stiff        M1  Stiff MuJoCo
    M2        MuJoCo, default      M2  MuJoCo
    M6        ComFree-Sim          M3  ComFreeV2
    M3        ComFree              M4  ComFreeV1
    M4        XPBD                 M5  XPBD

The two schemes share the labels M1-M5 but mean different models by them (codebase M3 is paper M4, for
example), so a label in a table is always a codebase name. The swap is done in one place, ``PAPER_MODELS``
below: add or rename a model there and every figure follows.

Figures:
    regret_summary_T<T>.pdf     success rate (%) and regret against the model, one row per object
    sr_sources_mppi.pdf         cube success rate of async MPPI per model and hand accuracy, in the eval
                                sim (mppi_async_results.csv, eval_mode kamino; the rollout-sim "self" runs
                                are left out) and on hardware (mppi_hardware_results.csv); no Kamino.
    sr_sources_stacked.pdf      the two above, stacked
    sr_sources_rl.pdf           cube success rate of RL per model and training arm (high-accuracy hand):
                                training sim, eval sim and hardware, from the collaborator's audited table
                                figure_sources_v1/sr_sources_T0.1_v1_data_coverage.csv, which is keyed by
                                *paper* model IDs (Multi = the multi-model policy). Bars: SD over 3 seeds
                                for training and eval sim, 95% Wilson for hardware.
    regret_vs_temp.pdf          regret against temperature
    sr_high_geometry.pdf        success rate at the high geometry, T = 0.1
    scene_renders.pdf           renders of the four hands and the duck's two approximations (needs mujoco)
    action_shots.pdf            the hand mid-turn with the cube, ball and duck, from
                                reorient_action_shots_<obj>_states.csv (needs mujoco), stacked in the
                                right third, and the hardware photo real_pic.jpg on the left
    contact_param_sweep.pdf     regret over each model's contact parameter grid (cube); the dotted box is
                                the nominal setting
    period_sweep_heatmaps.pdf   trajectory cost over control frequency x planning horizon, time-constrained
                                (async sweep) only, with the unconstrained (sync) real-time limit
    auc_vs_lowest_regret.pdf    time-constrained real-time area against the lowest trajectory cost,
                                unconstrained to time-constrained

Period sweep notes:
    * On the figures the sync sweep is labelled "Unconstrained" (the simulation waits for each plan) and
      the async sweep "Time-constrained" (the plan runs while the simulation moves on).
    * Cost is the whole-trajectory cost, running * 15/16 + terminal / 16 (the sweep's window at 64 ms is
      16 steps). It is linear, so applying it to the table means gives the metric's mean.
    * The real-time limit in both heat-map columns comes from the sync sweep (solo plan times): in each
      column, the cells below it have a mean plan time within the control period.
    * The ring marks each panel's lowest cost. Its +/- is an upper bound on the standard error,
      15/16 se_running + 1/16 se_terminal, since the tables do not hold the two terms' covariance.
    * AUC is the area under the real-time limit (horizon in s against frequency in Hz, trapezoid rule).

Style:
    --style serif (default) matches the collaborator's v1 figures: Liberation Serif, or Times New Roman
    where it is not installed. --style sans goes back to matplotlib's default sans-serif look.

Usage:
    python experiments/plot_paper_results.py [--input paper_res] [--out paper_res/plots] [--style serif|sans]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

#: The one font size every figure uses, in points.
FONT_PT = 12
BASE_RC = {
    "font.size": FONT_PT, "axes.titlesize": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT,
    "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT, "figure.titlesize": FONT_PT, "figure.labelsize": FONT_PT, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType fonts, as journals ask
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}
#: Font styles, chosen with --style. "serif" is Times, the font of IEEE's two-column templates (Liberation
#: Serif, its metric twin used in the collaborator's v1 figures, where Times is not installed); "sans" is
#: matplotlib's default look. All text is FONT_PT.
STYLES = {
    "serif": {"font.family": "serif", "mathtext.fontset": "stix",
              "font.serif": ["Times New Roman", "Times", "Liberation Serif", "STIXGeneral", "DejaVu Serif"]},
    "sans": {"font.family": "sans-serif", "mathtext.fontset": "dejavusans"},
}


def applyStyle(name: str):
    """Set the shared rcParams and the font style ``name`` (a key of STYLES)."""
    from matplotlib import font_manager
    plt.rcParams.update(BASE_RC)
    style = dict(STYLES[name])
    if "font.serif" in style:                        # only installed fonts, so matplotlib does not warn
        installed = {f.name for f in font_manager.fontManager.ttflist}
        style["font.serif"] = [f for f in style["font.serif"] if f in installed] or ["DejaVu Serif"]
    plt.rcParams.update(style)

#: Paper ID and name of each model, keyed by its codebase name (as in every input table), in paper order
#: (decreasing accuracy). The one place the codebase -> paper naming swap is made; see the module docstring.
PAPER_MODELS = {
    "M5": ("M0", "Kamino"),
    "M1": ("M1", "Stiff MuJoCo"),
    "M2": ("M2", "MuJoCo"),
    "M6": ("M3", "ComFreeV2"),
    "M3": ("M4", "ComFreeV1"),
    "M4": ("M5", "XPBD"),
}
MODEL_ORDER = list(PAPER_MODELS)
#: Run name of the eval simulator; it is not a rollout model in the period sweeps.
EVAL_MODEL = "M5"
SWEEP_MODELS = [m for m in MODEL_ORDER if m != EVAL_MODEL]
MODEL_COLORS = {"M5": "#4a3aa7", "M1": "#2a78d6", "M2": "#eb6834", "M6": "#e87ba4", "M3": "#1baf7a",
                "M4": "#eda100", "Multi": "#555555"}
#: Codebase name of each paper ID (the RL table is keyed by paper IDs).
CODE_FROM_PAPER = {pid: code for code, (pid, _) in PAPER_MODELS.items()}
#: Policies that are not one contact model: the RL multi-model policy (trained on M1-M5).
OTHER_MODELS = {"Multi": ("Multi", "Multi-model")}
TASK_NAMES = {"cube_reorient": "Cube", "ball_reorient": "Ball", "duck_reorient": "Duck"}
TEMP_ORDER = [0.5, 0.1, 0.02]
ACC_ORDER = ["low", "med", "high"]
ACC_LABELS = {"low": "Low accuracy", "med": "Medium accuracy", "high": "High accuracy"}
#: Regret summary: where the success-rate axis starts (percent) for objects whose rates are all high.
SR_FLOOR = {"cube_reorient": 40, "ball_reorient": 40}
ACC_SHORT = {"low": "Low acc.", "med": "Med. acc.", "high": "High acc."}
ACC_MARKERS = {"low": "^", "med": "s", "high": "o"}
ACC_OFFSETS = {"low": -0.2, "med": 0.0, "high": 0.2}
POINT = dict(markersize=4.5, elinewidth=0.9, capsize=2, linestyle="none")

#: The whole-trajectory metric's terminal weight: the sweep's window at 64 ms, round(1000 / 64).
W64 = 16
#: Heat-map horizon axis (s), log.
H_LIM = (0.0075, 1.75)
HORIZON_TICKS = [0.016, 0.064, 0.256, 1.28]
#: Real-time limit colour, apart from the blue ramp.
FRONTIER = "#e03131"
FRONTIER_STYLE = dict(color=FRONTIER, lw=1.8, ls=(0, (0.1, 1.6)), dash_capstyle="round")
#: Sequential ramp, low light -> high dark, shared by every heat map.
COST_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "cost", ["#e3eefc", "#86b6ef", "#2b79d7", "#114383", "#0a2447"])


def paperId(m: str) -> str:
    return {**PAPER_MODELS, **OTHER_MODELS}.get(m, (m, m))[0]


def modelName(m: str) -> str:
    return {**PAPER_MODELS, **OTHER_MODELS}.get(m, (m, m))[1]


def modelLabel(m: str) -> str:
    """One-line label, e.g. "M1 Stiff MuJoCo" (or "Multi-model")."""
    return modelName(m) if m in OTHER_MODELS else f"{paperId(m)} {modelName(m)}"


def modelTick(m: str) -> str:
    """Stacked label for a category axis, e.g. "M1\\nStiff\\nMuJoCo" or "M3\\nComFree\\nV2" (narrow enough
    for six models across half a page)."""
    return f"{paperId(m)}\n" + modelName(m).replace(" ", "\n").replace("FreeV", "Free\nV")


def ordered(values) -> list:
    """The run names in ``values`` that are paper models, in paper order."""
    present = set(values)
    return [m for m in MODEL_ORDER if m in present]


def save(fig, out_dir: Path, name: str, dpi: int = 300):
    path = out_dir / f"{name}.pdf"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"wrote {path}")


def styleAxes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)


def modelHandles(models, marker="o"):
    return [Line2D([], [], linestyle="", marker=marker, markersize=5, color=MODEL_COLORS[m], label=modelLabel(m))
            for m in models]


def accuracyHandles(short: bool = False):
    return [Line2D([], [], linestyle="", marker=ACC_MARKERS[a], markersize=5, color="#555555",
                   label=ACC_SHORT[a] if short else ACC_LABELS[a]) for a in ACC_ORDER]


# --------------------------------------------------------------------------- success rate and regret


def drawMetricByModel(ax, sub, task, models, metric: str, scale: float = 1.0):
    """``metric`` ("success_rate" or "regret_mean") against the rollout model: a point per hand accuracy at
    each model, with its 95% interval, multiplied by ``scale`` (100 for a rate in percent)."""
    styleAxes(ax)
    for acc in ACC_ORDER:
        sel = sub[(sub["task"] == task) & (sub["hand_acc"] == acc)].set_index("rollout_model").reindex(models)
        for k, m in enumerate(models):
            v = scale * float(sel.loc[m, metric])
            lo, hi = scale * float(sel.loc[m, f"{metric}_lo"]), scale * float(sel.loc[m, f"{metric}_hi"])
            if np.isnan(v):
                continue
            ax.errorbar(k + ACC_OFFSETS[acc], v, yerr=[[v - lo], [hi - v]], fmt=ACC_MARKERS[acc],
                        color=MODEL_COLORS[m], ecolor=MODEL_COLORS[m], **POINT)
    for k in range(len(models) - 1):
        ax.axvline(k + 0.5, color="#bbbbbb", linestyle=":", linewidth=0.7)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([paperId(m) for m in models])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(models) - 0.4)


def topLegends(fig, rows, top: float, row_h: float = 0.17):
    """Legends stacked above the axes, centred, one per entry of ``rows`` (a list of handle lists), the first
    at figure fraction ``top``; ``row_h`` is each row's height in inches."""
    H = fig.get_figheight()
    for k, handles in enumerate(rows):
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, top - k * row_h / H),
                   ncol=len(handles), frameon=False, handletextpad=0.25, columnspacing=1.4, borderaxespad=0,
                   borderpad=0.1)


def plotRegretSummary(cells: pd.DataFrame, temp: float, out_dir: Path):
    """Rows the objects; columns success rate and regret against the rollout model. One heading over each
    column, the object above each row, the paper model IDs under the bottom row and the accuracy legend
    inside the cube success panel. The cube and ball success axes start at SR_FLOOR (their rates are all high)."""
    sub = cells[cells["temperature"] == temp]
    models = ordered(sub["rollout_model"])
    tasks = [t for t in TASK_NAMES if t in set(sub["task"])]

    H = 1.75 * len(tasks) + 0.75
    fig, axes = plt.subplots(len(tasks), 2, figsize=(7.0, H), sharex=True, squeeze=False)
    for j, task in enumerate(tasks):
        drawMetricByModel(axes[j, 0], sub, task, models, "success_rate", scale=100)
        floor = SR_FLOOR.get(task, 0)
        axes[j, 0].set_ylim(floor - 2 if floor else -3, 104)
        axes[j, 0].set_yticks(range(floor, 101, 20))
        drawMetricByModel(axes[j, 1], sub, task, models, "regret_mean")
        axes[j, 1].set_ylim(bottom=0)
        axes[j, 0].text(0, 1.04, TASK_NAMES.get(task, task), transform=axes[j, 0].transAxes, ha="left",
                        va="bottom", fontsize=FONT_PT, fontweight="bold")
    for ax in axes.flat:
        ax.tick_params(labelsize=FONT_PT)
    fig.subplots_adjust(left=0.065, right=0.995, top=1 - 0.33 / H, bottom=0.3 / H, hspace=0.2, wspace=0.16)
    for ax, label in zip(axes[0], ["Success rate (%)", "Regret"]):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, box.y1 + 0.06 / H, label, ha="center", va="bottom", fontsize=FONT_PT)
    # the cube successes sit high, so the strip just above the axis floor holds the accuracy legend
    axes[0, 0].legend(handles=accuracyHandles(short=True), loc="lower left", ncol=3, frameon=False, fontsize=FONT_PT,
                      handletextpad=0.1, columnspacing=0.6, handlelength=1.0, borderpad=0.1, borderaxespad=0.15)
    save(fig, out_dir, f"regret_summary_T{temp:g}")


def plotHighGeometrySR(cells: pd.DataFrame, out_dir: Path):
    """Success rate of each model at the high geometry (hand and object accuracy high), T = 0.1, as bars
    grouped by object, with 95% Wilson intervals."""
    sub = cells[(cells["hand_acc"] == "high") & (cells["obj_acc"] == "high") & (cells["temperature"] == 0.1)]
    models = ordered(sub["rollout_model"])
    tasks = [t for t in TASK_NAMES if t in set(sub["task"])]
    x = np.arange(len(tasks)) * 1.3
    width = 0.62 / len(models)

    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    styleAxes(ax)
    for k, m in enumerate(models):
        rows = sub[sub["rollout_model"] == m].set_index("task").reindex(tasks)
        sr = 100 * rows["success_rate"].to_numpy(float)
        lo, hi = 100 * rows["success_rate_lo"].to_numpy(float), 100 * rows["success_rate_hi"].to_numpy(float)
        xs = x + (k - (len(models) - 1) / 2) * width
        ax.bar(xs, sr, width * 0.85, color=MODEL_COLORS[m], edgecolor="white", linewidth=0.4, zorder=3)
        ax.errorbar(xs, sr, yerr=np.vstack([sr - lo, hi - sr]), fmt="none", ecolor="#444444", elinewidth=0.7,
                    capsize=1.5, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_NAMES[t] for t in tasks])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.legend(handles=modelHandles(models, marker="s"), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False, handletextpad=0.2, columnspacing=0.8)
    save(fig, out_dir, "sr_high_geometry")


def wilson(k, n, z: float = 1.96):
    """Success rate k / n and its 95% Wilson score interval."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return p, centre - half, centre + half


#: Trial tables (hardware, async sim): object type -> task, and geometry names -> the accuracy names used here.
TRIAL_TASKS = {"cube": "cube_reorient", "ball": "ball_reorient", "duck": "duck_reorient"}
TRIAL_ACC = {"high": "high", "medium": "med", "med": "med", "low": "low"}


def loadTrials(df: pd.DataFrame, successes: str, trials: str) -> pd.DataFrame:
    """A trial table (models named as in the codebase, M1-M6) reduced to model, task, hand accuracy and the
    success rate with its 95% Wilson interval, from its ``successes`` and ``trials`` columns."""
    out = pd.DataFrame({"model": df["model"], "task": df["object_type"].map(TRIAL_TASKS),
                        "hand_acc": df["hand_geometry"].map(TRIAL_ACC)})
    out["sr"], out["sr_lo"], out["sr_hi"] = wilson(df[successes], df[trials])
    return out


#: The evaluations in the source plot, in slot order: key -> (legend label, marker fill style). The marker
#: shape is the hand accuracy, as in the regret summary; the fill is the evaluation.
SOURCES = {"training": ("Training sim", "left"),
           "kamino": ("Eval sim (M0)", "full"),
           "hardware": ("Hardware", "none")}
#: RL policies: training arm -> (offset within the model's slot, tick label).
RL_ARMS = {"nominal": (-0.3, "Nom."), "PG": (0.0, "PG"), "PGK": (0.3, "PGK"), "Mixed": (0.0, "Mixed")}
#: RL table: the collaborator's audited coverage table (paper model IDs; rate/lower/upper as fractions).
RL_TABLE = Path("figure_sources_v1") / "sr_sources_T0.1_v1_data_coverage.csv"
RL_EVALS = {"same": "training", "kamino": "kamino", "hardware": "hardware"}
#: Per-seed training successes and completed episodes, beside RL_TABLE.
RL_SEEDS = "sr_sources_T0.1_v1_training_model_sr_per_seed.csv"


def loadRL(path: Path) -> pd.DataFrame:
    """The RL rows of the coverage table that hold a result: model (codebase name, or "Multi"), arm,
    source and success rate in percent with its 95% Wilson interval, on counts pooled over the seeds:
    training from the per-seed table next to it (``RL_SEEDS``: successes / completed episodes in each seed's
    last 50 updates), eval sim and hardware from the table's rate and n ("3 x 640" -> 1920 cases)."""
    df = pd.read_csv(path)
    df = df[(df["method"] == "RL") & df["status"].str.startswith("verified")].copy()
    seeds = pd.read_csv(path.parent / RL_SEEDS).groupby(["model", "arm"])[["successes", "completed_episodes"]].sum()
    trials = [seeds.loc[(m, g), "completed_episodes"] if e == "same" else
              int(np.prod([int(v) for v in str(n).split(" x ")]))
              for m, g, e, n in zip(df["model"], df["group"], df["evaluation"], df["n"])]
    wins = [seeds.loc[(m, g), "successes"] if e == "same" else round(r * t)
            for m, g, e, r, t in zip(df["model"], df["group"], df["evaluation"], df["rate"], trials)]
    sr, lo, hi = wilson(wins, trials)
    return pd.DataFrame({"model": df["model"].map(lambda m: CODE_FROM_PAPER.get(m, m)),
                         "task": df["task"], "arm": df["group"], "source": df["evaluation"].map(RL_EVALS),
                         "sr": 100 * sr, "sr_lo": 100 * lo, "sr_hi": 100 * hi})


def sourcePoint(ax, x, r, color, marker, fill):
    """One success rate with its bar, drawn at ``x`` with the source's fill style."""
    sr, lo, hi = float(r["sr"]), float(r["sr_lo"]), float(r["sr_hi"])
    ax.errorbar(x, sr, yerr=[[max(0, sr - lo)], [max(0, hi - sr)]], fmt=marker,
                markerfacecolor="white" if fill == "none" else color, markerfacecoloralt="white",
                fillstyle="full" if fill == "none" else fill, markeredgecolor=color, markeredgewidth=1.0,
                color=color, zorder=3, **POINT)                  # as in the regret summary


def sourceAxes(ax, groups, sub_ticks=None, sub_labels=None, vertical: bool = False):
    """Shared dressing of a source panel: group separators, the sub-slot ticks (``vertical``: turned on end,
    for labels too wide to sit side by side), model IDs below them. Without sub-slots the model IDs are the
    tick labels, as in the regret summary."""
    styleAxes(ax)
    for k in range(len(groups) - 1):
        ax.axvline(k + 0.5, color="#bbbbbb", linestyle=":", linewidth=0.7, zorder=0)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(-3, 104)
    ax.set_yticks(range(0, 101, 20))
    if sub_ticks is None:
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(["Multi-model" if m == "Multi" else paperId(m) for m in groups])
        ax.tick_params(axis="x", length=0)
        return
    ax.set_xticks(sub_ticks)
    ax.set_xticklabels(sub_labels, fontsize=FONT_PT, rotation=90 if vertical else 0)
    ax.tick_params(axis="x", length=2, pad=1.5)
    depth = 0.52 * FONT_PT * max(len(t) for t in sub_labels) if vertical else FONT_PT
    for k, m in enumerate(groups):                     # the model ID, a line below the sub-slot labels
        ax.annotate("Multi-model" if m == "Multi" else paperId(m), xy=(k, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -depth - 6), textcoords="offset points", ha="center", va="top",
                    fontsize=FONT_PT, fontweight="bold")


def sourceHandles(keys):
    """Legend handles for the evaluation sources ``keys``: a grey circle in each source's fill style."""
    grey = "#555555"
    return [Line2D([], [], linestyle="", marker="o", markersize=5.5,
                   markerfacecolor="white" if SOURCES[k][1] == "none" else grey, markerfacecoloralt="white",
                   fillstyle="full" if SOURCES[k][1] == "none" else SOURCES[k][1], markeredgecolor=grey,
                   markeredgewidth=0.9, label=SOURCES[k][0]) for k in keys]


def panelHeader(ax, label: str, groups):
    """A bold ``label`` at the axes' top left (as each regret-summary row has) and, on the same line, one
    legend per handle group: the first just after the label, the last flush right."""
    ax.text(0, 1.02, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=FONT_PT, fontweight="bold")
    kw = dict(frameon=False, handletextpad=0.15, columnspacing=0.6, handlelength=1.0, borderaxespad=0, borderpad=0.05)
    for k, handles in enumerate(groups):
        x = 1.0 if k == len(groups) - 1 else 0.075 + 0.4 * k
        leg = ax.legend(handles=handles, ncol=len(handles), loc="lower right" if x == 1.0 else "lower left",
                        bbox_to_anchor=(x, 1.0), **kw)
        if k < len(groups) - 1:
            ax.add_artist(leg)


def plotSourceSR(out_dir: Path, hardware=None, async_runs=None, rl=None, task: str = "cube_reorient"):
    """Cube success rate by evaluation, as two figures with models by paper ID, and the two stacked
    (sr_sources_stacked.pdf, MPPI above RL).

    sr_sources_mppi.pdf: async MPPI per model and hand accuracy, in the eval sim (mppi_async_results.csv,
    eval_mode "kamino"; the rollout-sim "self" runs are left out) and on hardware (mppi_hardware_results.csv),
    with 95% Wilson intervals; no Kamino rollouts.
    sr_sources_rl.pdf: high-accuracy hand, per model and training arm, the training-sim success rate, the eval
    sim and hardware, from the collaborator's coverage table (``RL_TABLE``). M0 Kamino has only the PG fine-tune
    of the Mixed policy (one seed, so no bars on its sim points; rows added from
    kamino_mixed_warmstart_PG_results_EN.csv and the hardware chart success_rates_all.png)."""
    mpc = {}
    if async_runs is not None:
        runs = async_runs[async_runs["eval_mode"] == "kamino"]
        if not runs.empty:
            mpc["kamino"] = loadTrials(runs, "sim_successes", "sim_episodes")
    if hardware is not None:
        mpc["hardware"] = loadTrials(hardware, "successes", "trials")
    for key, t in mpc.items():
        t[["sr", "sr_lo", "sr_hi"]] *= 100
        mpc[key] = t[t["task"] == task]

    rl = rl[rl["task"] == task] if rl is not None else pd.DataFrame(columns=["model", "source"])
    # inches: (MPPI header, plot, ticks), (RL header, plot, vertical ticks)
    m_top, m_bot, r_top, r_bot, plot_h = 0.3, 0.3, 0.3, 0.78, 2.3
    stack_h = 1.8                                  # each plot's height in the stacked figure
    if mpc:
        H = m_top + plot_h + m_bot
        fig, ax = plt.subplots(figsize=(7.0, H))
        drawMppiSR(ax, mpc, "Cube")
        fig.subplots_adjust(left=0.085, right=0.995, top=1 - m_top / H, bottom=m_bot / H)
        save(fig, out_dir, "sr_sources_mppi")
    if not rl.empty:
        H = r_top + plot_h + r_bot
        fig, ax = plt.subplots(figsize=(7.0, H))
        drawRlSR(ax, rl, "Cube")
        fig.subplots_adjust(left=0.085, right=0.995, top=1 - r_top / H, bottom=r_bot / H)
        save(fig, out_dir, "sr_sources_rl")
    if mpc and not rl.empty:                       # the two stacked, MPPI above RL
        H = m_top + stack_h + m_bot + r_top + stack_h + r_bot
        fig, (ax_m, ax_r) = plt.subplots(2, 1, figsize=(7.0, H))
        drawMppiSR(ax_m, mpc, "MPPI")
        drawRlSR(ax_r, rl, "RL")
        fig.subplots_adjust(left=0.085, right=0.995, top=1 - m_top / H, bottom=r_bot / H,
                            hspace=(m_bot + r_top) / stack_h)
        save(fig, out_dir, "sr_sources_stacked")


def drawMppiSR(ax, mpc: dict, label: str):
    """The MPPI success-rate panel: per model, the hand accuracies (marker shape) side by side, and within
    each the evaluation sources (fill); ``label`` bold at the top left; the legend inside, lower left."""
    models = [m for m in ordered(pd.concat(mpc.values())["model"]) if m != EVAL_MODEL]
    keys = [k for k in SOURCES if k in mpc]
    for mi, m in enumerate(models):
        for gi, acc in enumerate(ACC_ORDER):
            x = mi + (gi - 1) * 0.29
            for si, key in enumerate(keys):
                row = mpc[key][(mpc[key]["model"] == m) & (mpc[key]["hand_acc"] == acc)]
                if not row.empty:
                    sourcePoint(ax, x + (si - (len(keys) - 1) / 2) * 0.09, row.iloc[0], MODEL_COLORS[m],
                                ACC_MARKERS[acc], SOURCES[key][1])
    sourceAxes(ax, models)
    ax.set_ylabel("Success rate (%)")
    ax.text(0, 1.02, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=FONT_PT, fontweight="bold")
    # two rows under the M1 and M2 points (the lowest there is ~25%): accuracies above, sources below
    acc, src = accuracyHandles(short=True), sourceHandles(keys)
    src += [Line2D([], [], linestyle="", label="")] * (len(acc) - len(src))
    ax.legend(handles=row_major(acc + src, len(acc)), ncol=len(acc), loc="lower left", frameon=True,
              framealpha=0.9, edgecolor="none", handletextpad=0.2, handlelength=1.0, columnspacing=0.6,
              labelspacing=0.15, borderpad=0.1, borderaxespad=0.1)


def drawRlSR(ax, rl: pd.DataFrame, label: str):
    """The RL success-rate panel: per model, the training arms side by side, and within each the evaluation
    sources; ``label`` bold at the top left with the source legend on its line."""
    models = ordered(rl["model"]) + (["Multi"] if "Multi" in set(rl["model"]) else [])
    keys = [k for k in SOURCES if k in set(rl["source"])]
    ticks, labels = [], []
    for mi, m in enumerate(models):
        if m == "Multi":
            arms = ["Mixed"]
        elif m == EVAL_MODEL:                          # M0 Kamino: only the PG fine-tune of the Mixed policy
            arms = [a for a in RL_ARMS if a in set(rl.loc[rl["model"] == m, "arm"])]
        else:
            arms = ["nominal", "PG", "PGK"]
        for arm in arms:
            x = mi + (0.0 if len(arms) == 1 else RL_ARMS[arm][0])
            ticks.append(x)
            labels.append(RL_ARMS[arm][1])
            got = rl[(rl["model"] == m) & (rl["arm"] == arm)]
            if got.empty:
                ax.text(x, 2, "n/a", ha="center", va="bottom", fontsize=FONT_PT, color="#999999")
            for si, key in enumerate(keys):
                row = got[got["source"] == key]
                if not row.empty:
                    sourcePoint(ax, x + (si - (len(keys) - 1) / 2) * 0.085, row.iloc[0], MODEL_COLORS[m],
                                ACC_MARKERS["high"], SOURCES[key][1])
    sourceAxes(ax, models, ticks, labels, vertical=True)
    ax.set_ylabel("Success rate (%)")
    panelHeader(ax, label, [sourceHandles(keys)])


def row_major(handles, ncol: int):
    """Reorder legend handles so a legend of ``ncol`` columns reads them row by row (matplotlib fills
    columns first)."""
    rows = -(-len(handles) // ncol)
    return [handles[r * ncol + c] for c in range(ncol) for r in range(rows) if r * ncol + c < len(handles)]


def plotRegretByTemp(cells: pd.DataFrame, out_dir: Path):
    """Regret against temperature (log axis): one panel per object, one line per model and hand accuracy.
    Regret is scored at each cell's own temperature, so the lines show how it moves, not which is best."""
    temps = sorted(t for t in TEMP_ORDER if t in set(cells["temperature"]))
    models = ordered(cells["rollout_model"])
    tasks = [t for t in TASK_NAMES if t in set(cells["task"])]

    fig, axes = plt.subplots(1, len(tasks), figsize=(7.0, 2.2), squeeze=False)
    for j, task in enumerate(tasks):
        ax = axes[0, j]
        styleAxes(ax)
        for m in models:
            for acc in ACC_ORDER:
                sel = (cells[(cells["task"] == task) & (cells["rollout_model"] == m) & (cells["hand_acc"] == acc)]
                       .set_index("temperature").reindex(temps))
                v = sel["regret_mean"].to_numpy(float)
                lo, hi = sel["regret_mean_lo"].to_numpy(float), sel["regret_mean_hi"].to_numpy(float)
                ax.errorbar(temps, v, yerr=np.vstack([v - lo, hi - v]), fmt=ACC_MARKERS[acc] + "-",
                            color=MODEL_COLORS[m], ecolor=MODEL_COLORS[m], markersize=3.5, linewidth=0.9,
                            elinewidth=0.7, capsize=1.5, alpha=0.9)
        ax.set_xscale("log")
        ax.set_xticks(temps)
        ax.set_xticklabels([f"{t:g}" for t in temps])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("Temperature")
        ax.set_title(TASK_NAMES.get(task, task))
    axes[0, 0].set_ylabel("Regret")
    handles = [Line2D([], [], color=MODEL_COLORS[m], lw=1.2, label=modelLabel(m)) for m in models] + accuracyHandles()
    fig.legend(handles=handles, loc="center left", frameon=False, bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(w_pad=0.8)
    save(fig, out_dir, "regret_vs_temp")


# --------------------------------------------------------------------------- period sweeps


def wholeCost(df: pd.DataFrame) -> pd.Series:
    """Whole-trajectory cost per run: running time-average * (W64 - 1)/W64 + terminal / W64."""
    return df["running_mean"] * (W64 - 1) / W64 + df["terminal_mean"] / W64


def wholeCostSE(row) -> float:
    """An upper bound on the standard error of the whole-trajectory cost (no covariance in the tables)."""
    return float(row["running_se"] * (W64 - 1) / W64 + row["terminal_se"] / W64)


def planMs(df: pd.DataFrame, mode: str) -> pd.Series:
    """Mean plan time (ms) per run: solo for sync, the run's own for async."""
    return df["solo_plan_ms"] if mode == "sync" else df["plan_ms"]


def realTime(ok: np.ndarray) -> int:
    """How many horizons, from the shortest, are real-time before the first that is not."""
    return len(ok) if ok.all() else int(np.argmin(ok))


def realTimeArea(df: pd.DataFrame, mode: str) -> float:
    """Area under a model's real-time limit: the longest real-time horizon (s) in each control period,
    integrated over control frequency (Hz) by the trapezoid rule. Units are Hz * s."""
    freqs, limits = [], []
    for period in sorted(df["control_dt_ms"].unique()):
        run = df[df["control_dt_ms"] == period].sort_values("horizon_s")
        n = realTime(planMs(run, mode).to_numpy(float) <= period)
        freqs.append(1e3 / period)
        limits.append(run["horizon_s"].to_numpy(float)[n - 1] if n > 0 else 0.0)
    order = np.argsort(freqs)
    f, h = np.asarray(freqs)[order], np.asarray(limits)[order]
    return float(np.sum(np.diff(f) * (h[:-1] + h[1:]) / 2))


def cellEdges(hs: np.ndarray, top=None) -> np.ndarray:
    """Horizon edges of one period's column on the log axis, halfway between horizons. ``top`` (if given)
    replaces the upper edge, so every column ends at one flat line."""
    lh = np.log(hs)
    mid = (lh[1:] + lh[:-1]) / 2
    e = np.exp(np.r_[2 * lh[0] - mid[0], mid, 2 * lh[-1] - mid[-1]])
    if top is not None:
        e[-1] = top
    return e


def plotHeatPanel(ax, df: pd.DataFrame, limit_df: pd.DataFrame, norm, cols, top: float):
    """One model's sweep: a column per control period (rising frequency to the right), its horizons on the
    log axis, the real-time limit taken from ``limit_df`` (the sync sweep), and a ring on the lowest cost.
    Returns (lowest cost, its standard-error bound)."""
    best = None
    for j, period in enumerate(cols):
        run = df[df["control_dt_ms"] == period].sort_values("horizon_s")
        if run.empty:
            continue
        hs = run["horizon_s"].to_numpy(float)
        y = wholeCost(run).to_numpy(float)
        e = cellEdges(hs, top)
        ax.pcolormesh([j - 0.5, j + 0.5], e, y[:, None], cmap=COST_CMAP, norm=norm, edgecolors="face",
                      linewidth=0.2, rasterized=False)
        k = int(np.nanargmin(y))
        if best is None or y[k] < best[0]:
            best = (y[k], wholeCostSE(run.iloc[k]), j, np.sqrt(e[k] * e[k + 1]))

    fx, fy = [], []
    for j, period in enumerate(cols):
        run = limit_df[limit_df["control_dt_ms"] == period].sort_values("horizon_s")
        if run.empty:
            if fx and not np.isnan(fx[-1]):
                fx, fy = fx + [np.nan], fy + [np.nan]
            continue
        e = cellEdges(run["horizon_s"].to_numpy(float), top)
        n = realTime(planMs(run, "sync").to_numpy(float) <= period)   # NaN plan times count as not real-time
        fx += [j - 0.5, j + 0.5]
        fy += [e[n]] * 2
    ax.plot(fx, fy, zorder=5, **FRONTIER_STYLE)

    if best is not None:                                # a black ring with a white halo: visible on any blue
        ax.scatter(best[2], best[3], s=30, facecolor="none", edgecolor="white", linewidth=2.0, zorder=6)
        ax.scatter(best[2], best[3], s=30, facecolor="none", edgecolor="black", linewidth=0.9, zorder=7)
    ax.set_yscale("log")
    ax.set_ylim(H_LIM[0], top)
    ax.set_yticks(HORIZON_TICKS)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    shown = range(0, len(cols), 2)                     # every other period, so the labels have room
    ax.set_xticks(list(shown))
    ax.set_xticklabels([f"{1e3 / cols[k]:.3g}\n{cols[k]:.0f}" for k in shown], fontsize=FONT_PT)
    ax.tick_params(axis="y", labelsize=FONT_PT)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    return best[:2] if best is not None else None


def plotSweeps(sync: pd.DataFrame, asyn: pd.DataFrame, out_dir: Path):
    """The time-constrained (async) sweep, one panel per rollout model in a two-column grid, one colour scale,
    the real-time limit from the unconstrained (sync) sweep, and a box with each panel's lowest cost and the
    limit's AUC. The colour bar and legend fill the grid's spare slot."""
    models = [m for m in SWEEP_MODELS if m in set(sync["model"]) and m in set(asyn["model"])]
    cols = sorted(set(asyn["control_dt_ms"]), reverse=True)           # high Hz on the right
    vals = wholeCost(asyn[asyn["model"].isin(models)]).to_numpy(float)
    # The colour scale runs to the 95th percentile; larger outliers are drawn in the top colour.
    norm = mcolors.Normalize(np.nanmin(vals), np.nanpercentile(vals, 95), clip=True)
    top = max(cellEdges(g.sort_values("horizon_s")["horizon_s"].to_numpy(float))[-1]
              for t in (sync, asyn) for _, g in t.groupby(["model", "control_dt_ms"]))

    ncol = 2
    nrow = -(-len(models) // ncol)
    H = 1.75 * nrow + 0.75
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, H), sharex=True, sharey=True, squeeze=False)
    flat = axes.ravel()
    for k, model in enumerate(models):
        ax = flat[k]
        limit_df = sync[sync["model"] == model]
        best = plotHeatPanel(ax, asyn[asyn["model"] == model], limit_df, norm, cols, top)
        lines = [f"Min. Cost: {best[0]:.2f} ± {best[1]:.2f}"] if best is not None else []
        lines.append(f"AUC: {realTimeArea(limit_df, 'sync'):.1f} Hz·s")
        ax.text(0.015, 0.03, "\n".join(lines), transform=ax.transAxes, ha="left", va="bottom", fontsize=FONT_PT,
                linespacing=1.15, zorder=8,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", lw=0.4, alpha=0.95))
        ax.set_title(modelLabel(model), fontweight="bold", pad=3)
        if k + ncol >= len(models):                   # nothing below: this panel carries the x labels
            ax.xaxis.set_tick_params(labelbottom=True)
    fig.supylabel("Planning horizon [s]", x=0.0, fontsize=FONT_PT)
    fig.supxlabel("Control frequency [Hz] / period [ms]", y=0.0, fontsize=FONT_PT)
    fig.subplots_adjust(left=0.085, right=0.99, top=1 - 0.3 / H, bottom=0.62 / H, hspace=0.3, wspace=0.07)

    spare = flat[len(models):]
    for ax in spare:
        ax.set_axis_off()
    if len(spare):                                    # the colour bar and legend in the first spare slot
        slot = spare[0]
        cax = slot.inset_axes([0.06, 0.74, 0.88, 0.1])
        cb = fig.colorbar(cm.ScalarMappable(norm, COST_CMAP), cax=cax, orientation="horizontal")
        cb.set_label("Trajectory cost", fontsize=FONT_PT, labelpad=3)
        cax.xaxis.set_label_position("top")
        cax.tick_params(labelsize=FONT_PT, length=2)
        cb.outline.set_visible(False)
        ring = Line2D([], [], linestyle="", marker="o", markersize=6, markerfacecolor="none",
                      markeredgecolor="black")
        slot.legend([Line2D([], [], **FRONTIER_STYLE), ring], ["Real-time limit", "Lowest cost"],
                    loc="upper center", bbox_to_anchor=(0.5, 0.56), ncol=2, frameon=False, handlelength=2.0,
                    columnspacing=1.2, handletextpad=0.4)
    save(fig, out_dir, "period_sweep_heatmaps")


def plotAUCvsRegret(sync: pd.DataFrame, asyn: pd.DataFrame, out_dir: Path):
    """Each model at its async real-time AUC: the lowest trajectory cost in the sync sweep (hollow) and in
    the async sweep (filled), joined by an arrow from sync to async."""
    models = [m for m in SWEEP_MODELS if m in set(sync["model"]) and m in set(asyn["model"])]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    styleAxes(ax)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    ax.margins(x=0.12)
    for m in models:
        s, a = sync[sync["model"] == m], asyn[asyn["model"] == m]
        area = realTimeArea(a, "async")
        s_cost, a_cost = float(wholeCost(s).min()), float(wholeCost(a).min())
        ax.annotate("", xy=(area, a_cost), xytext=(area, s_cost),
                    arrowprops=dict(arrowstyle="-|>", color=MODEL_COLORS[m], lw=1.0, shrinkA=4, shrinkB=4),
                    zorder=2)
        ax.scatter(area, s_cost, s=32, facecolor="white", edgecolor=MODEL_COLORS[m], linewidth=1.2, zorder=3)
        ax.scatter(area, a_cost, s=32, color=MODEL_COLORS[m], edgecolor="white", linewidth=0.5, zorder=3)
        ax.annotate(paperId(m), (area, a_cost), xytext=(5, 0), textcoords="offset points", ha="left",
                    va="center", color=MODEL_COLORS[m], fontweight="bold")
    ax.scatter([], [], s=32, facecolor="white", edgecolor="#555555", linewidth=1.2, label="Unconstrained")
    ax.scatter([], [], s=32, color="#555555", edgecolor="white", label="Time-constrained")
    ax.set_xlabel("Time-constrained AUC [Hz·s]")
    ax.set_ylabel("Lowest trajectory cost")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2,
              columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, out_dir, "auc_vs_lowest_regret")


# --------------------------------------------------------------------------- contact parameter sweep

#: Action shots: the state shown for each object, as (episode id, frame) in reorient_action_shots_<obj>_states.csv.
#: Picked from the mid-turn frames for many finger links in contact and a clearly turned object.
ACTION_SHOTS = {
    "cube": ("3562d068", 1),     # 95° turn about -y, 30% through, five links in contact
    "ball": ("110c8f7c", 2),     # 180° turn about a face diagonal, 51% through, four links in contact
    "duck": ("66e0e732", 3),     # 180° turn about a face diagonal, 76% through, on its side, four links in contact
}
#: Hand joint columns of the action-shot tables, in the leap scenes' qpos order (16 hand joints, then the object).
HAND_JOINTS = [f"q_{f}_{j}" for f in ("if", "mf", "rf") for j in ("mcp", "rot", "pip", "dip")] + \
              ["q_th_cmc", "q_th_axl", "q_th_mcp", "q_th_ipl"]
OBJ_POSE = ["obj_x", "obj_y", "obj_z", "obj_qw", "obj_qx", "obj_qy", "obj_qz"]


def renderState(xml: str, qpos: np.ndarray, distance: float = 0.28, azimuth: float = 160,
                elevation: float = -35, width: int = None, height: int = None, fit: float = None) -> np.ndarray:
    """A MuJoCo render (``width`` x ``height`` pixels) of a leap eval scene at ``qpos`` (hand joints, then the
    object's free joint), looking at the middle of the hand and object (RENDER_PX square by default). The goal marker is hidden;
    the ground is kept."""
    import mujoco

    width, height = width or RENDER_PX, height or RENDER_PX

    model = mujoco.MjModel.from_xml_path(str(SCENE_DIR / xml))
    data = mujoco.MjData(model)
    goal = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "goal")
    for g in range(model.ngeom):
        if goal >= 0 and _isUnder(model, model.geom_bodyid[g], goal):
            model.geom_group[g] = HIDDEN_GROUP
    data.qpos[:len(qpos)] = qpos
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat = _visibleCentre(model, data)            # the hand and object together
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    opt = mujoco.MjvOption()
    opt.geomgroup[HIDDEN_GROUP] = 0
    opt.sitegroup[:] = 0
    return _snap(model, data, cam, opt, width, height, fit)


#: The hardware photo for the action-shot figure, in the input directory, and the part of it shown
#: (left, top, right, bottom as fractions of its width and height): the hand and cube, a little margin.
REAL_PHOTO = "real_pic_2.png"
PHOTO_CROP = (0.305, 0.17, 0.75, 1.0)                    # inside the screenshot's black side bars


def figLetter(ax, letter: str, right: bool = False):
    """A white bold "(letter)" on a dark box at the top left (``right``: top right) of an image panel."""
    ax.text(0.97 if right else 0.03, 0.96, f"({letter})", transform=ax.transAxes, ha="right" if right else "left",
            va="top", fontsize=FONT_PT,
            color="white", fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.5))


def plotActionShots(input_dir: Path, out_dir: Path):
    """The leap hand mid-reorientation of the cube, ball and duck (one recorded state each, ACTION_SHOTS),
    rendered in the eval scenes and stacked in the right third, lettered (b)-(d); the hardware photo
    (REAL_PHOTO, if present) fills the left two thirds, lettered (a). The renders are wide so the three
    stack to the photo's height."""
    try:
        import mujoco  # noqa: F401
    except ImportError:
        print("skipping action shots: mujoco is not installed in this Python")
        return
    states = []
    for obj, (episode, frame) in ACTION_SHOTS.items():
        path = input_dir / f"reorient_action_shots_{obj}_states.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        row = df[(df["episode_id"].astype(str) == episode) & (df["frame"] == frame)]
        if row.empty:
            print(f"action shots: {obj} episode {episode} frame {frame} is not in {path.name}")
            continue
        r = row.iloc[0]
        states.append((obj, r[HAND_JOINTS + OBJ_POSE].to_numpy(float)))
    if not states:
        print("skipping action shots: no reorient_action_shots_*_states.csv")
        return
    from PIL import Image, ImageOps
    photo_path = input_dir / REAL_PHOTO
    photo = None
    if photo_path.exists():
        im = ImageOps.exif_transpose(Image.open(photo_path))
        l, t, r, b = PHOTO_CROP
        photo = np.asarray(im.crop((int(l * im.width), int(t * im.height), int(r * im.width), int(b * im.height))))

    W, gap = 3.5, 0.03                                   # inches: one column wide
    tile_w = (W - gap) / 3 if photo is not None else W   # the renders' column
    photo_w = W - gap - tile_w if photo is not None else 0
    H = photo_w * photo.shape[0] / photo.shape[1] if photo is not None else 0.62 * W
    tile_h = (H - gap * (len(states) - 1)) / len(states)
    fig = plt.figure(figsize=(W, H))
    letters = iter("abcd")
    if photo is not None:                               # the photo on the left, lettered first
        ax = fig.add_axes([0, 0, photo_w / W, 1])
        ax.imshow(photo)
        ax.set_axis_off()
        figLetter(ax, next(letters))
    x0 = (photo_w + gap) / W if photo is not None else 0
    for k, (obj, qpos) in enumerate(states):
        y0 = H - (k + 1) * tile_h - k * gap
        ax = fig.add_axes([x0, y0 / H, tile_w / W, tile_h / H])
        ax.imshow(renderState(f"env_leap_eval_{obj}.xml", qpos, distance=0.42, width=1800, height=1800,
                              fit=tile_w / tile_h))
        ax.set_axis_off()
        figLetter(ax, next(letters))
    fig.savefig(out_dir / "action_shots.pdf", dpi=600, bbox_inches=None)    # exact size, no trim
    plt.close(fig)
    print(f"wrote {out_dir / 'action_shots.pdf'}")


#: The two contact parameters each model swept, as (x column, y column, x label, y label), in paper order.
#: The ``p_`` columns are the rollout model's; the ``m_`` columns move with them one for one.
CONTACT_SWEEP = {
    "M2": ("p_solref_timeconst", "p_solref_dampratio", "Time constant [s]", "Damping ratio"),
    "M6": ("p_alpha", "p_gamma", "α", "γ"),
    "M3": ("p_stiffness", "p_damping", "Stiffness", "Damping"),
    "M4": ("p_relaxation", "p_contact_compliance", "Relaxation", "Compliance"),
}


def fmtValue(v: float) -> str:
    """A compact tick label: 2 significant figures, short scientific form for very small or large values."""
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    if -3 <= e <= 3:
        return f"{float(f'{v:.2g}'):g}"
    return f"{v / 10 ** e:.2g}e{e}"


def plotContactSweep(sweep: pd.DataFrame, out_dir: Path, task: str = "cube_reorient"):
    """Regret over each model's contact parameter grid, 2 x 2, one shared colour bar. The dotted box is the
    nominal setting."""
    models = [m for m in CONTACT_SWEEP if m in set(sweep["rollout_model"])]
    sub = sweep[(sweep["sweep_status"] == "done") & (sweep["task"] == task) & (sweep["rollout_model"].isin(models))]
    norm = mcolors.Normalize(sub["regret_mean"].min(), sub["regret_mean"].max())

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), squeeze=False)
    for ax, m in zip(axes.ravel(), models):
        x_col, y_col, x_label, y_label = CONTACT_SWEEP[m]
        g = sub[sub["rollout_model"] == m]
        xs, ys = np.sort(g[x_col].unique()), np.sort(g[y_col].unique())
        xi = {v: k for k, v in enumerate(xs)}
        yi = {v: k for k, v in enumerate(ys)}
        Z = np.full((len(ys), len(xs)), np.nan)
        for _, r in g.iterrows():
            Z[yi[r[y_col]], xi[r[x_col]]] = r["regret_mean"]
        ax.pcolormesh(np.arange(len(xs) + 1) - 0.5, np.arange(len(ys) + 1) - 0.5, np.ma.masked_invalid(Z),
                      cmap=COST_CMAP, norm=norm, shading="flat")
        for _, r in g[g["is_nominal"] == True].iterrows():          # noqa: E712 (boolean column)
            corner = (xi[r[x_col]] - 0.5, yi[r[y_col]] - 0.5)
            ax.add_patch(Rectangle(corner, 1, 1, fill=False, edgecolor="white", linewidth=2.0, zorder=5))
            ax.add_patch(Rectangle(corner, 1, 1, fill=False, edgecolor="black", linewidth=1.1,
                                   linestyle=(0, (1, 1)), zorder=6))
        # every other value labelled, so the labels sit level and legible
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([fmtValue(v) if k % 3 == 0 else "" for k, v in enumerate(xs)], fontsize=FONT_PT)
        ax.set_yticks(range(len(ys)))
        ax.set_yticklabels([fmtValue(v) if k % 2 == 0 else "" for k, v in enumerate(ys)], fontsize=FONT_PT)
        ax.tick_params(length=2)
        ax.set_xlim(-0.5, len(xs) - 0.5)
        ax.set_ylim(-0.5, len(ys) - 0.5)
        ax.set_xlabel(x_label, labelpad=1.5)
        ax.set_ylabel(y_label, labelpad=1.5)
        ax.set_title(modelLabel(m))
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.1, right=0.88, top=0.95, bottom=0.09, hspace=0.45, wspace=0.34)
    cax = fig.add_axes([0.9, 0.09, 0.016, 0.86])
    cb = fig.colorbar(cm.ScalarMappable(norm, COST_CMAP), cax=cax)
    cb.set_label("Regret")
    cb.outline.set_visible(False)
    save(fig, out_dir, "contact_param_sweep")


# --------------------------------------------------------------------------- scene renders

#: Where the leap scene XMLs live (the hand and object scenes include the default ground).
SCENE_DIR = Path(__file__).resolve().parents[1] / "scenes" / "leap"
#: Pixels per side of each rendered image.
RENDER_PX = 600
#: Geom group the hidden parts are moved to; the render's option turns this group off.
HIDDEN_GROUP = 5
#: Geom group of the contact (collision) geoms in the leap scenes; visuals are group 1.
COLLISION_GROUP = 3


def _isUnder(model, body: int, root: int) -> bool:
    """True if ``body`` is ``root`` or one of its descendants."""
    while body != 0:
        if body == root:
            return True
        body = model.body_parentid[body]
    return body == root


#: Margin kept around the drawn geometry when a render is fitted to it, as a fraction of its size.
FIT_MARGIN = 0.05


def _snap(model, data, cam, opt, width: int, height: int, fit: float = None) -> np.ndarray:
    """Render the scene. With ``fit`` (a width / height ratio), also render MuJoCo's segmentation, find the
    pixels of every geom but the ground, and crop to them (plus FIT_MARGIN) at that ratio: the subject fills
    the frame however the camera is placed, as long as it is in view."""
    import mujoco

    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)      # room for a wide image
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.update_scene(data, camera=cam, scene_option=opt)
    img = renderer.render().copy()
    if fit is None:
        renderer.close()
        return img
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=cam, scene_option=opt)
    seg = renderer.render()
    renderer.close()
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0) & (seg[..., 0] != floor)
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return img
    y0, y1, x0, x1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    h, w = (y1 - y0) * (1 + 2 * FIT_MARGIN), (x1 - x0) * (1 + 2 * FIT_MARGIN)
    h, w = max(h, w / fit), max(w, h * fit)                # grow the short side to the ratio
    h, w = min(h, height, width / fit), min(w, width, height * fit)   # but stay inside the image
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    top = int(round(np.clip(cy - h / 2, 0, height - h)))
    left = int(round(np.clip(cx - w / 2, 0, width - w)))
    return img[top:top + int(round(h)), left:left + int(round(w))]


def _visibleCentre(model, data, collision_only: bool = False) -> np.ndarray:
    """The middle of the bounding box of the geoms a render draws (not the ground, not hidden ones; the
    collision group only with ``collision_only``, otherwise everything but it)."""
    shown = [g for g in range(model.ngeom) if model.geom_bodyid[g] != 0 and model.geom_group[g] != HIDDEN_GROUP
             and (model.geom_group[g] == COLLISION_GROUP) == collision_only]
    pts = data.geom_xpos[shown]
    return (pts.min(axis=0) + pts.max(axis=0)) / 2


def _standUpright(model, data):
    """Turn the hand, which is fixed to the world with the palm as its root, so its fingers point up
    (+z), then lift it so its lowest geom sits just above the ground."""
    import mujoco

    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm")
    align = np.array([np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0])     # a turn about y that takes +x to +z
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, align, model.body_quat[palm])
    model.body_quat[palm] = quat
    mujoco.mj_forward(model, data)
    hand_geoms = [g for g in range(model.ngeom) if _isUnder(model, model.geom_bodyid[g], palm)]
    lowest = min(data.geom_xpos[g][2] - model.geom_rbound[g] for g in hand_geoms)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    model.body_pos[palm, 2] += (data.geom_xpos[floor][2] + 0.01) - lowest


def renderScene(xml: str, show: str, centre: str, distance: float, azimuth: float, elevation: float,
                lift: float = 0.0, collision_only: bool = False, width: int = None,
                height: int = None, fit: float = None, hand_qpos=None) -> np.ndarray:
    """One MuJoCo render of a leap scene: ``show`` is "hand" (hide the object and goal) or "object" (hide
    the hand and goal). The ground is kept. With ``collision_only``, only the contact geoms (group 3) are
    shown. A hand is stood upright with its fingers straight, unless ``hand_qpos`` (its joint angles) is
    given: then it stays mounted as in the scene, in that pose. Returns an RGB image."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SCENE_DIR / xml))
    data = mujoco.MjData(model)
    obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj")
    goal = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "goal")
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        if b == 0:                                  # the world's geoms: the ground
            continue
        under_obj = obj >= 0 and _isUnder(model, b, obj)
        under_goal = goal >= 0 and _isUnder(model, b, goal)
        hide = (not under_obj) if show == "object" else (under_obj or under_goal)
        if collision_only and model.geom_group[g] != COLLISION_GROUP:
            hide = True
        if hide:
            model.geom_group[g] = HIDDEN_GROUP
    if show == "object" and collision_only:
        # the collision spheres drawn solid rather than see-through
        for g in range(model.ngeom):
            if model.geom_group[g] == COLLISION_GROUP and _isUnder(model, model.geom_bodyid[g], obj):
                model.geom_rgba[g, 3] = 1.0
    if hand_qpos is not None:
        data.qpos[:len(hand_qpos)] = hand_qpos
    elif show == "hand":
        _standUpright(model, data)
    mujoco.mj_forward(model, data)

    if centre == "visible":                            # the middle of what is drawn
        target = _visibleCentre(model, data, collision_only)
    else:
        target = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, centre)].copy()
    target[2] += lift
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat = target
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    opt = mujoco.MjvOption()                     # MuJoCo's default hides the collision group
    opt.geomgroup[HIDDEN_GROUP] = 0
    opt.geomgroup[COLLISION_GROUP] = 1 if collision_only else 0
    opt.sitegroup[:] = 0                         # the goal marker and other sites are not drawn
    width, height = width or RENDER_PX, height or RENDER_PX
    return _snap(model, data, cam, opt, width, height, fit)


def plotSceneSummary(input_dir: Path, out_dir: Path):
    """The study's hands 2 x 2 in the left two thirds, lettered (a)-(d) at their top right: the eval hand,
    then the high, medium and low accuracy hands (the lower two as their collision geometry); the duck's
    medium and low accuracy approximations (collision geometry) stacked in the right third, (e) and (f).
    The hands are mounted as in the scenes, in the cube action shot's grasp (ACTION_SHOTS), and every tile is
    seen from the action shots' camera angle. The objects themselves are shown in action_shots.pdf."""
    try:
        import mujoco  # noqa: F401
    except ImportError:
        print("skipping scene figure: mujoco is not installed in this Python")
        return

    # (name, scene, collision only)
    hands = [
        ("eval hand", "env_leap_eval_cube.xml", False),
        ("high hand", "env_leap_rollout_cube_high_high.xml", False),
        ("med hand", "env_leap_rollout_cube_med_high.xml", True),
        ("low hand", "env_leap_rollout_cube_low_high.xml", True),
    ]
    # the duck's two approximations (collision geometry)
    ducks = [
        ("duck med", "env_leap_rollout_duck_med_foam16a.xml"),
        ("duck low", "env_leap_rollout_duck_low_foam4.xml"),
    ]
    # the hands' pose: the cube action shot's (as in manipulation)
    episode, frame = ACTION_SHOTS["cube"]
    states = pd.read_csv(input_dir / "reorient_action_shots_cube_states.csv")
    row = states[(states["episode_id"].astype(str) == episode) & (states["frame"] == frame)]
    grasp = row.iloc[0][HAND_JOINTS].to_numpy(float) if not row.empty else None
    view = dict(azimuth=160, elevation=-35)              # the action shots' camera angle

    W, gap = 3.5, 0.03                                   # inches: one column wide
    side = (W - 2 * gap) / 3                             # a 3 x 2 grid of square tiles
    H = 2 * side + gap
    fig = plt.figure(figsize=(W, H))
    letters = iter("abcdefgh")

    def tile(col, row):
        return fig.add_axes([col * (side + gap) / W, (1 - row) * (side + gap) / H, side / W, side / H])

    for k, (_, xml, coll) in enumerate(hands):           # the hands 2 x 2 in the left two thirds
        img = renderScene(xml, "hand", "visible", distance=0.45, collision_only=coll, width=1400, height=1400,
                          fit=1.0, hand_qpos=grasp, **view)
        ax = tile(k % 2, k // 2)
        ax.imshow(img)
        ax.set_axis_off()
        figLetter(ax, next(letters), right=True)
    for k, (_, xml) in enumerate(ducks):                 # the ducks stacked in the right third
        # the action shots' tilt, swung 90 degrees round to the duck's side profile
        img = renderScene(xml, "object", "obj", distance=0.3, collision_only=True, width=1400, height=1400,
                          fit=1.0, **{**view, "azimuth": view["azimuth"] - 90})
        ax = tile(2, k)
        ax.imshow(img)
        ax.set_axis_off()
        figLetter(ax, next(letters))
    fig.savefig(out_dir / "scene_renders.pdf", dpi=600, bbox_inches=None)    # exact size, no trim
    plt.close(fig)
    print(f"wrote {out_dir / 'scene_renders.pdf'}")


# --------------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=Path("paper_res"), help="directory of the paper tables")
    p.add_argument("--out", type=Path, default=None, help="output directory (default: <input>/plots)")
    p.add_argument("--style", choices=sorted(STYLES), default="serif",
                   help="font style: serif (matches the v1 figures) or sans (matplotlib default)")
    args = p.parse_args()
    applyStyle(args.style)

    out_dir = args.out or args.input / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = pd.read_csv(args.input / "final_results.csv")
    cells = cells[cells["analysis_status"] == "done"].dropna(subset=["regret_mean"])
    for temp in TEMP_ORDER:
        if temp in set(cells["temperature"]):
            plotRegretSummary(cells, temp, out_dir)
    hw_path, async_path = args.input / "mppi_hardware_results.csv", args.input / "mppi_async_results.csv"
    rl_path = args.input / RL_TABLE
    plotSourceSR(out_dir, pd.read_csv(hw_path) if hw_path.exists() else None,
                 pd.read_csv(async_path) if async_path.exists() else None,
                 loadRL(rl_path) if rl_path.exists() else None)
    plotRegretByTemp(cells, out_dir)
    plotHighGeometrySR(cells, out_dir)
    plotSceneSummary(args.input, out_dir)
    plotActionShots(args.input, out_dir)
    sweep_path = args.input / "sweep_results.csv"
    if sweep_path.exists():
        plotContactSweep(pd.read_csv(sweep_path), out_dir)

    sync = pd.read_csv(args.input / "Sync_period_sweep_summary.csv")
    asyn = pd.read_csv(args.input / "Async_period_sweep_summary.csv")
    plotSweeps(sync, asyn, out_dir)
    plotAUCvsRegret(sync, asyn, out_dir)


if __name__ == "__main__":
    main()
