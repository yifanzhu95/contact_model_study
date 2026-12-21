# Continuing development

Run commands from the extracted root. Use Linux with symlink support, CPython 3.12 and a separate output directory per invocation. Runtime checks use Python assertions. Keep them enabled. Treat learner checkpoints as trusted research files because deserialization loads Python objects. Verify the archive first.

## Set up and check

```bash
python3.12 -m venv ../contact-rl-env
source ../contact-rl-env/bin/activate
python -m pip install -r requirements.txt
python -B scripts/verify.py
python -B tests/check_plans.py
python -B tests/check_handoff.py
python -B tests/check_history.py
python -B tests/check_domains.py
python -B tests/check_learner.py
python -B tests/check_policies.py
python -B tests/check_parents.py
python -B analysis/rebuild.py --out ../recomputed
python -B scripts/rl.py check --model M2 --arm nominal --out ../import-check
```

The requirements capture versions observed in the working environment. They provide a starting point for dependency resolution. A fresh installation was not tested. For table checks alone, NumPy suffices. Plot export also needs Matplotlib. The policy, domain and parent tests require PyTorch. The learner check uses RSL-RL on CPU with synthetic observations and performs no writes to checkpoints. The full import check requires the simulation stack. To reproduce the archived GPU environment, use the CUDA 13.0 build of PyTorch, a compatible NVIDIA driver, `nvidia-smi` and writable Warp caches. The CPU checks do not require a running GPU.

The launcher supplies the study's local ComFree packages. Do not install a second copy over them. The captured ComFree 0.3.0 metadata lists Warp 1.15.0 while the working study uses Warp 1.17.0 with Newton 1.6.0. The runtime gate checks the latter. Verify kernels on the target machine before scaling. If the original environment was split across two locations, `CONTACT_RL_EXTRA` may point to the additional MuJoCo site-packages directory. A normal single-environment install should leave it unset.

## Prepare and launch

The CLI takes a registry tuple. Available training seeds are 21023, 21047 and 21071. M0 warm evaluation uses 21023. Omit `--execute` to inspect a plan. `check` always runs a CPU check. `--device` selects one physical GPU index or UUID. The subprocess sees it as CUDA device 0.

The following examples are independent except where they name an earlier output. Start with the evaluation or a two-update training check. Two updates still use the full batch of 8192 worlds × 32 controls, so memory use can be substantial.

```bash
# Score the archived endpoint on the fixed full-geometry Kamino evaluation.
python -B scripts/rl.py evaluate --model M2 --arm PG --seed 21023 --out ../eval-pg --execute

# Train a fresh nominal M2 policy and branch from that local checkpoint.
python -B scripts/rl.py train --model M2 --arm nominal --seed 21023 --updates 2 --out ../nominal-new --execute
python -B scripts/rl.py train --model M2 --arm PG --seed 21023 --from-stage ../nominal-new/stage --updates 2 --out ../pg-new --execute

# Resume the archived PG endpoint or a local PG stage, respectively.
python -B scripts/rl.py resume --model M2 --arm PG --seed 21023 --updates 2 --out ../pg-continued --execute
python -B scripts/rl.py resume --model M2 --arm PG --seed 21023 --from-stage ../pg-new/stage --updates 2 --out ../pg-next --execute

# Evaluate a new, trusted, matching actor with its own embedded contract.
python -B scripts/rl.py evaluate --actor ../pg-next/stage/actor.pt --out ../eval-next --execute

# Exercise the separate G and Mixed branches.
python -B scripts/rl.py train --model M1 --arm G --seed 21047 --updates 2 --out ../stiff-g --execute
python -B scripts/rl.py train --model Multi --arm Mixed --seed 21047 --updates 2 --out ../mixed-new --execute
```

For a trusted local export, `evaluate --actor` reads its embedded contract and selects the registered model, arm and seed. Explicit selectors must match. The launcher checks input and action widths and the goal table. It records the actor hash and update count in `launch.json`. An early DR export missing its arm must match a registered hash. Only the warm PG branch has a Kamino evaluation template. Keep cold PG evidence separate.

When a DR training command omits `--from-stage`, the launcher selects the archived nominal parent. `--updates` is an additional budget. For the M2 example, 1550 nominal updates followed by 650 PG updates reproduce the recorded budget, subject to the stopping rule. Two-update branches demonstrate the interface only. Use the registry's `total_updates` and subtract the parent count for other single-model budgets.

## Inspect or recover a run

- `launch.json` records the template, staged module hashes, command and offset. The launcher constructs the environment as well, so replay through the CLI. The folder contains symlinks to the release assets. Keep the release at the same path for the lifetime of the run.
- The runner writes `stage/manifest.json`, `updates.jsonl`, domain evidence, a source snapshot and the commit receipt. Check the receipt and the stage result before reading `actor.pt`. For assessment, inspect `case_results.npz` and `result.json`. Check that all 640 planned cases are accounted for.
- To move a local run, stop its writer and copy the entire `stage/` folder, including `manifest.json`, `committed.json` and `commits/`. Pass the copied folder to `--from-stage` with a fresh `--out`. Leave the receipt intact. The launcher resolves both files inside the selected copy even if the receipt records old absolute paths. It checks both hashes during planning. Standard and stiff training recheck the receipt and both files at load time. Keep the input stage unchanged while starting the new run. Preserve any failure records.
- Same-phase continuation restores weights, optimizer, normalization, random-number state and saved visible worlds. A new DR branch resets worlds for the new bank while retaining the learner. Hidden physics warm starts are rebuilt. Local adaptive history starts at the new invocation, so a resumed plateau decision can differ from an uninterrupted run.
- For a custom experiment copy the matching JSON outside the release and pass `--spec`. Read the consumer in [Training](TRAINING.md) before changing a field. Use a fresh nominal root for changed semantics and carry the same custom specification into its DR descendants. The validator rejects incompatible parents. Existing seed and backend checks remain in place. To add a seed, update registry selection and the relevant bank and qualification checks in a development copy.

## Kamino and Mixed boundaries

```bash
python -B scripts/rl.py evaluate --model M0 --arm warm_PG --seed 21023 --out ../warm-eval --execute
python3 -B scripts/materialize_kamino.py --out ../kamino-source
```

The first command uses the common evaluator for the archived actor. For the exact historical warm evaluation logic see `experiments/kamino/source/evaluate_warm.py`. The second command expands the deduplicated scientific files, per-rank domain arrays, model assets and initializer for review. It launches no workers.

The distributed M0 run used four native collectors and one global learner. Worker ownership, live transport configuration, allocation controls and the original cluster are outside this release. The old manager contains expired campaign conditions. Port the collector and validate its rank/domain mapping, one global update and persistence before attempting a restart. The local CLI supports fresh Mixed training and evaluation. Restoring a Mixed training stage needs a separate loader for its per-pool state, including ordering, static bank hashes, RNG and counters. Both unsupported restart routes fail explicitly.
