# RL: C6 PPO policies for the LEAP cube task

This folder is the RL handoff (GitHub release `rl-handoff-20261215-a2982cfc`,
`Contact_Model_RL_Handoff.zip`, by weihao8) ported into this repo. It trains
RSL-RL PPO policies with the handoff's selected recipe, **C6**, on one contact
model at a time, from the study's own simulators. It also runs the shared
five-backend policy and the archived evaluation on Kamino (M5).

The handoff's own guides are in [`docs/`](docs). Read
[`docs/TRAINING.md`](docs/TRAINING.md) for the observation, reward, PPO update
and numerical guards, and [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for what
the archived results mean. Where those guides give commands, paths or model
numbers, this README overrides them.

## Model IDs

Here, as everywhere in this repo, models are M1–M6. The handoff's documents,
result tables and the registry's `paper_id` column renumber them. Its
`legacy_id` column, its source code and saved policies use this repo's IDs.

| This repo | Contact model | Handoff "paper" ID | Archived C6 arms |
| --- | --- | --- | --- |
| M1 | Stiff MuJoCo | M1 | nominal, G, PG, PGK |
| M2 | MuJoCo soft | M2 | nominal, G, PG, PGK |
| M3 | ComFree (`comfree_warp_v1`) | M4 | nominal, G, PG, PGK |
| M4 | XPBD | M5 | nominal, G, PG |
| M5 | Kamino | M0 | warm_PG (evaluation target) |
| M6 | ComFree-Sim (`comfree_warp` 0.3) | M3 | nominal, G, PG, PGK |
| Multi | One policy over five backends | Multi | Mixed |

Arms: `nominal` trains without randomization. `P` varies object mass, inertia
and friction, `G` the collision geometry, and `K` backend contact parameters.
Each DR arm branches from its model's nominal parent.

## Layout

| Path | Contents |
| --- | --- |
| `ContactModelStudy/RL/*.py` | The handoff's RL package: RSL-RL agent and vec-env, encodings, domain randomization, policy export |
| `ContactModelStudy/RL/recipe/` | The C6 recipe's modules (training, environments, domains, profiles, support, multi, evaluation). They import each other by bare name, so they run from a per-run copy, never in place |
| `ContactModelStudy/Drivers/train_rl.py` | The launcher, ported from the handoff's `scripts/rl.py` |
| `scenes/rl/` | The calibrated 70 g scenes, mesh variants, start banks (`initialization_xy`), the 20-goal table and the runtime lock |
| `configs/rl/` | C6 specs per model and arm, and `experiment_registry.csv`: the 61 archived runs, their budgets and results |
| `ContactModelStudy/RL/docs/`, `LICENSES/` | The handoff's guides and its upstream licences and change notices |

Not in git: the archive's 1.6 GB of trained policies, parent stages and
experiment banks. They stay in the extracted handoff
(`~/Desktop/Projects/Contact_Model_RL` on the lab 4090). The launcher reads
them only when a run needs one. Point it there with `--archive` or
`CONTACT_RL_ARCHIVE`.

## Install

In `contact_comfree2`, on top of the usual install:

```bash
pip install -e ".[rl]"      # rsl-rl-lib 5.5.1, tensordict 0.15.2, torch 2.14.1 (cu130)
```

The recipe checks its runtime before each run. It needs MuJoCo 3.14,
MJWarp 3.14, Warp 1.17, Newton 1.6, `comfree_warp` 0.3.0 and RSL-RL 5.5.1, and
`ContactModelStudy` imported from this repo.

## Run

```bash
D=ContactModelStudy/Drivers/train_rl.py
python $D check --model M2 --out results/rl/check_m2          # CPU: imports, scenes, banks, reward
python $D train --model M2 --updates 2 --out results/rl/m2_try --execute
python $D train --model M6 --updates 1900 --out results/rl/m6_nominal --execute
python $D resume --model M2 --from-stage results/rl/m2_try/stage --updates 100 --out results/rl/m2_more --execute
python $D evaluate --actor results/rl/m2_more/stage/actor.pt --out results/rl/m2_eval --execute

export CONTACT_RL_ARCHIVE=~/Desktop/Projects/Contact_Model_RL
python $D train --model M2 --arm PG --updates 650 --out results/rl/m2_pg --execute   # from the archived nominal parent
python $D evaluate --model M2 --arm PG --out results/rl/m2_pg_archived_eval --execute
```

- **Plan first.** Without `--execute`, a training command only prepares the run
  folder and its `launch.json`. `check` always runs, on the CPU.
- **New folder per run.** `--out` must not exist. Runs go under `results/`,
  which git ignores.
- **Updates.** `--updates` is the additional PPO budget. One update is
  8192 worlds × 32 control steps. The recipe's stopping rule can end a run
  earlier. The archived nominal budgets are in the registry's `total_updates`
  column, e.g. M2 1550 and M6 1900 for seed 21023.
- **Seeds.** The registered seeds are 21023 (default), 21047 and 21071.
- **Speed.** On the RTX 4090, one update takes about 2 s for M2 or M6 alone,
  about 3.3 s each with two runs sharing the GPU, plus about a minute of kernel
  compilation per run.
- **Evaluation.** `evaluate` scores an actor on the fixed full-geometry Kamino
  (M5) set: 32 starts × 20 goals = 640 cases.

Each run folder holds:
- `launch.json`, with the command, the module hashes and the update offset;
- `stage/`, with `manifest.json`, `updates.jsonl` (one line per update),
  `committed.json`, `checkpoint.pt` and `actor.pt` (TorchScript, carrying its
  contract), plus a source snapshot;
- TensorBoard logs under `stage/logs`.

To continue a run, pass its `stage/` folder to `--from-stage` with a new `--out`.

## What the port changed

The recipe's modules are byte-identical to the handoff's except its path
adapters: `support/workspace.py`, `common.py`, `paths.py`,
`runtime_unified_v2.py` and both `mesh_bank.py` copies. They now take the repo
as the root, `scenes/rl` as the assets, and the installed ComFree packages
instead of the handoff's vendored copies.

In `ContactModelStudy` itself:
- **Per-world reset and capacity checks.** The handoff's patches added
  `ResetWorlds` and `CheckCapacity` to `VectorizedSimulator`,
  `VectorizedMujoco`, `Kamino` and `ComFreeV2`. They now match the handoff
  byte for byte.
- **`LeapReorient`.** `calcCosts` and `isSuccess` take an optional per-world
  goal table (`goals=`), and `goalRow` builds one row.
- **Calibrated scenes.** `getModelPath` returns the calibrated RL scenes when
  `RL_FINAL_MODELS` is set. The launcher sets it for its runs; MPPI never does.
- **Actuator table.** The table behind the `w_ctrl` cost is now built only
  when `calcCosts` needs it. Building it eagerly made `isSuccess` and
  `isFailure` fail on the RL scenes, whose actuators have activation dynamics.
- **`Tasks/Registry.py`** is new, from the handoff.

## Checked during the port (Dec 2026)

- **Archive integrity.** All 2,194 archive files matched their hashes
  (`scripts/verify.py`).
- **CPU self-checks.** The handoff's seven pass in `contact_comfree2`. Its
  `numpy==2.5.4` pin isn't needed; it runs on the env's 2.2.6.
- **Two-update comparison.** Ported two-update M2 and M6 runs match the
  handoff as shipped, run in the same env, within the shipped code's own
  run-to-run spread. Two shipped M2 runs differ from each other by as much as
  the port differs from either: GPU physics is not bit-reproducible.
- **Repo tests.** The repo's fast tests pass, except
  `test_contact_param_sweep.py` (9 tests) and the planner's free-energy test.
  Both fail the same way on the commit before the port.

## Not done or not supported

- **M3 runs on unpatched ComFree.** The handoff trained M3 on its own
  `comfree_warp_v1` with a geometry-index repair (see
  `LICENSES/MODIFICATIONS.md`). Here M3 runs on the installed, unpatched
  package, and the launcher warns about it.
- **Distributed Kamino training and Mixed restarts.** Distributed Kamino
  (`M5 warm_PG`) training and restarting a Mixed run need collectors that are
  not in the handoff. The launcher refuses both.
- **Archived tables.** `analysis/rebuild.py` and the result tables stay in the
  archive. They were not ported.
