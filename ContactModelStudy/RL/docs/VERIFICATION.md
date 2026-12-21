# Verification and gaps

This release was assembled on December 14, 2026. Validation used the available Linux Python 3.12 research environment. No training job, GPU physics run or new robot experiment was launched during handoff.

On December 15, 2026, a second Linux CPython 3.12 environment used 69 distributions copied from local installations according to `requirements.txt` and dependency metadata. `pip check` passed. Checks ran without the original project on the import path or `CONTACT_RL_EXTRA`. The CPU tests included building Newton rollout and evaluation scenes and running synthetic PPO updates. This exercise did not test installation from a package index.

| Check | Coverage |
| --- | --- |
| `scripts/verify.py` | SHA-256 and length of each indexed file, plus registry, early exports and scientific source mappings |
| `tests/check_plans.py` | 61 evaluation plans, 60 training plans, 57 same-stage plans and five intentionally unsupported routes |
| `tests/check_handoff.py` | Matched 61 actor contracts to the registry. Rejected missing and conflicting inputs. Checked M2 PG and M1 G with copied stages before and after the original path disappeared, including changed receipts and missing or corrupt state. The process launch was mocked. |
| `tests/check_history.py` | 494 early case arrays, 24 screen results, the withdrawn paired test mean and all 43 measured recipe events |
| `tests/check_policies.py` | 61 scripted exports loaded on CPU. Each returned finite 4 × 16 output for a 4 × 159 input and matched learner actor tensors and normalization. Verified 60 paired states, 15 G banks, warm initializer lineage and the separate cold update-258 checkpoint. |
| `tests/check_domains.py` | Reconstructed 57 single-model banks and checked all 39 Mixed pools against saved state, assignments, five-backend counts and update records. |
| `tests/check_learner.py` | Restored actor, critic and optimizer on CPU for all 61 entries. Compared deterministic outputs with the scripted actors. Exercised an in-memory PPO update on synthetic data for M2 PG, M1 G and Mixed. |
| `tests/check_parents.py` | 57 same-stage and 42 nominal-to-DR compatibility checks, including scene, start bank, seed, stage, sampling and recipe fields |
| `scripts/rl.py check` | CPU imports, model compilation, 70 g mass, 16 actuator states, banks and a known reward. Tested M2 nominal, M1 nominal, M1 G, M3 G, M4 G, M4 PGK, M5 PG, Multi Mixed and M0 warm_PG. |
| `analysis/rebuild.py` | Historical counts, all 60 primary arrays, paper endpoint cases and reported group statistics, and three warm assessments. Regenerated summary and goal CSVs matched the included versions. |
| `analysis/transfer/early_clipping.py` | Recomputed all five CSVs from 280 recorded episodes. Files matched byte for byte. |
| `analysis/rl_preview/render_preview.py` | The rendered PNG matched the original preview byte for byte. The two illustrative H.264 videos each have 161 frames at 1600 × 1224. |

## Rebuild the optional analyses

Run the first command in the study environment. The preview uses its own plotting environment. Copy the preview folder first because the original renderer writes beside its inputs.

```bash
python -B analysis/transfer/early_clipping.py --out ../transfer-check
cp -r analysis/rl_preview ../rl-preview-check
python3.12 -m venv ../preview-env
../preview-env/bin/python -m pip install numpy==2.5.5 matplotlib==3.11.2 SciencePlots==2.2.2 pypdf==7.2.0
../preview-env/bin/python -B ../rl-preview-check/render_preview.py
sha256sum ../rl-preview-check/preview/sr_sources_RL_v1.png
```

The observed PNG digest was `631ace8331d2198c26350568cefa279e55dd9f7d76c731a1d18cd4fab36fda1f`. Font and rendering environments can affect image bytes. Check the input table and caption separately.

## What remains to test

The host could not access an NVIDIA driver. No GPU update, numerical equivalence across devices, fresh dependency installation or real-time replay is certified. The first target-machine check should load a known actor, reproduce a 640-case evaluation and inspect technical flags. Then run two nominal updates and a continuation. Review manifest hashes, valid counts, losses and both normalization counts before committing compute to a full run. The historical TorchScript format triggers a deprecation warning in the observed PyTorch version. Keep an archived actor as a comparison fixture if migrating export formats.

The release includes selected historical checkpoints, source snapshots, per-case arrays, late project results and required assets. It excludes old cloud control state, environments, caches, superseded intermediate checkpoint series, raw video capture and pre-search investigations unrelated to the retained workflow. Some evidence embeds the original absolute paths for traceability. These are not input locations for the local launcher. The [development guide](CONTINUING_DEVELOPMENT.md) lists the boundaries for Mixed and M0 restarts.
