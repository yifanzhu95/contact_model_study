# Experiment history and data guide

Use the campaign names below as search keys. Model numbers in older filenames follow the [legacy mapping](../README.md#which-model-is-which). The paper IDs in the registry take precedence for current comparisons.

## 1. Goal20 reward search, November 20–22

The starting point is the prepared XY bank and 20 fixed goals. See [first_screen.csv](../experiments/reward_search/first_screen.csv). R0–R5 used seed 9017 and checkpoints at 200 and 400 updates. Each of the 24 preliminary evaluations covered six starts × 20 goals. The native M2 and legacy M5 transfer evaluations need separate columns.

| Recipe | Main distinction in this screen |
| --- | --- |
| R0 | Reward every strict-success control |
| R1 | Shift emphasis to arrival |
| R2 | Increase the arrival recipe's discount to 0.997 |
| R3 | Test denser arrival shaping |
| R4 | Reduce exploration, initial learning rate and entropy coefficient |
| R5 | Add three-frame history to the R4 settings |

For example, at update 400 R1 reached 76.67% on M2 versus 48.33% for R0, but the transfer results were 20.00% and 15.83%. The short screen justified further experiments. Its small start set could not settle the final choice.

The search continued through terminal-success variants, clipping changes, critic inputs, pose history, action limits and initialization contrasts. [Selected attempts](../experiments/reward_search/selected_attempts.csv) links 52 selected exports and their specs. The 20,073 rows in `logged_updates.csv` cover recorded segments. Check prefix counts before combining them. The [case index](../experiments/reward_search/case_index.csv) covers 260 historical assessments, including intermediate checkpoints. Some intermediate actors are represented by digest only.

**Withdrawn result.** R15pc H3 at 1200 updates with seeds 9017 and 9029 averaged 74.0625% on the recorded test, below 80%. The recommendation was withdrawn because runs used full evaluation geometry in training, started physical and mesh DR from scratch and lacked a matched 4096×64 versus 8192×32 comparison. Keep the [deviation record](../experiments/reward_search/protocol_withdrawal.json) with the paired audit and test CSVs. These runs remain useful for diagnosing choices. They cannot establish the preferred high-geometry staged recipe.

## 2. Recipe comparison and selection, November 22–25

Under `experiments/recipe_comparison`, the [dual14h index](../experiments/recipe_comparison/dual14h/case_index.csv) contains 234 assessment arrays. The original and extension holdouts have distinct banks. Their start counts and denominators vary. Use the assessment summaries and the original split for each row.

The later equal-stage comparison has [27 run records](../experiments/recipe_comparison/recipe_index.csv) with 17 distinct specifications, 54 phase exports and 87,348 logged update rows. Shared prefixes and follow-ups are related observations. Of 201 evaluation events, 43 contain measured results, totaling 27,520 cases. Only 14 of 27 DR endpoints have measured endpoint evaluations. A skipped or missing event has no measured success rate.

The [candidate table](../experiments/recipe_comparison/candidate_table.csv) explains the conservative reference choice. The best measured intermediate count was 363/640. C6 seed 11047 achieved 361/640 at its DR endpoint. C6 seed 11023 was retained as a practical reference after 1450 nominal and 700 DR updates. Its stage training rates were 98.05% and 96.77%, with 303 arrivals, 284 stable cases, 274 final successes and 21 drops in transfer. The choice considered retention, drops, training repeatability and action simplicity. It was not the maximum observed arrival count.

The `70g` folder preserves C6 and C6L99 specifications and calibration/bank-generation sources. The released main runs use the calibrated 70 g scenes and the assets at the root. Do not substitute the earlier search banks. The pre-calibration 11023 reference and the main 21023 seed have different provenance.

## 3. Comparison cohorts and independent evaluation

| Dataset | What belongs together | Purpose |
| --- | --- | --- |
| [Paper tables](../results/paper/data_dictionary.csv) | 42 single-model endpoints plus 3 Mixed, 28,800 cases | Main comparison, accepted training updates, per-goal results and endpoint coverage |
| [Primary extension](../results/extended/primary_60_endpoints_paper_names.csv) | Same 45 plus 15 G-only, 38,400 cases | Assess geometry alone with matching nominal parents |
| [Historical appendix](../results/extended/all_72_endpoints.csv) | Primary 60 plus 9 former stiff MuJoCo and 3 retrained ComFree nominal, 46,080 cases | Preserve the cohort selection decision. No pooling of superseded runs. |
| [Kamino follow-up](../experiments/kamino/warm_results.csv) | One warm-start trajectory assessed three times | Examine adaptation within a fixed policy lineage |

For current plots, read [summary.csv](../results/recomputed/summary.csv). It reports mean percentage and sample SD in percentage points across three seed-level values. A result of 81.61% ± 3.54 pp for ComFreev2 PGK describes three trained policies. It is not an estimate from 1920 independently trained policies. The shared Mixed policies vary widely by seed. Single-model DR adds training time to the common nominal prefix, and adaptive stopping yields different budgets. The comparisons do not isolate a pure causal effect of domain randomization.

The primary evaluation uses seed 77731, the first 32 prepared validation starts, all 20 goals, nominal full-geometry Kamino and deterministic actions. All 640 planned cases remain in the denominator. Exclude the initial state from arrival. Score controls 1 through 500.

| Field | Interpretation |
| --- | --- |
| `strict_arrival` | At least one post-action strict success, including a later failure |
| `stable` | At least 16 consecutive strict controls and no drop or technical failure |
| `final_strict` | Strict success at termination |
| `drop`, `postarrival_drop` | Object-center drop, and whether the case also had an arrival |
| `technical`, `preparation_failed` | Numerical or initialization issue. Track separately while retaining the planned denominator. |
| `bank_row`, `goal_id` | Pairing keys for comparisons using the same bank, split and evaluation settings |

Use the registry's `evidence` directory for each endpoint. All 60 primary endpoints include `runner.json`. Each of the 57 single-backend runs has a top-level `domain_bank.npz`. Each Mixed run stores 13 banks under `models/<pool>/domain_bank.npz`, with four unsplit backends and nine mesh groups for legacy M3. The per-pool files include physical parameters, mesh indices and native readbacks. Use `model_updates.jsonl` for the five backend counts in each Mixed update. Some stage logs start at a resumed segment. For the 45 paper runs use the merged accepted-update tables `02_training_sr_per_update.csv` and `03_training_reward_per_update.csv`. Consult [coverage](../results/paper/04_data_coverage.csv) before plotting. Do not interpolate periodic independent evaluations from training curves. The dated selection tables record earlier decisions and use legacy IDs.

## 4. Transfer analysis and figure preparation

The two MP4s under `results/media` show one starting row across goals for M2 PG seed 21023 and paper M3 PGK seed 21047. The latter filename uses legacy M6. The videos illustrate behavior. Use the case arrays to estimate success rates.

The [RL preview](../analysis/rl_preview/preview/sr_sources_RL_v1.pdf) compares own-training, independent Kamino and selected hardware observations. Read its [caption](../analysis/rl_preview/preview/sr_sources_RL_v1_caption.txt) for cohort selection and intervals. Its 40 estimates occupy 48 possible slots, including 10 measured hardware estimates. Missing hardware observations and unrun XPBD PGK remain missing. This is a manuscript preview. Hardware rates are conditional on the selected actors.

The [transfer audit](../analysis/transfer/interpretation.txt) studies the target integration and deployment clipping chain, using 280 episodes selected by the input metadata. The logged window begins at the first policy action. Require at least 90% time coverage for a 1, 2 or 5 second window. Compare later outcomes after removing early arrivals for the corresponding analysis. The audit is observational. Apparent mesh overlap is sensitive to the reconstruction. Clipping differences alone do not establish why policies succeed or fail.

## 5. Last Kamino work, December 1–4

The cold PG branch reached 8/640 at update 201. The saved cold state subsequently reached update 258. There is no corresponding measured 640-case result for 258 in this release. The file `cold_last_segment.jsonl` contains all 258 update rows. The separately archived update-201 evidence overlaps this history.

The warm branch used the Mixed seed 21047 initializer at update 1800. Use `policies/Multi/Mixed/s21047/warm_initializer.pt` for exact lineage. It is the standalone parent saved in that run. The delivery actor and learner slot have different serialization. The new PG run used seed 21023, restored actor, critic and normalizers, reset the optimizer and applied PG from the first rollout. The initial learning rate was 0.0001. The adaptive maximum was lowered from 0.01 to 0.0003. See [recorded change](../experiments/kamino/source_learning_rate_design.json).

| New updates | Strict arrivals | Stable | Final strict | Evaluation device group |
| --- | --- | --- | --- | --- |
| 0 | 522/640 (81.56%) | 505 | 484 | A |
| 10 | 531/640 (82.97%) | 522 | 502 | A |
| 140 | 513/640 (80.16%) | 507 | 506 | B |

The last state represents 36,700,160 new attempted transitions. It ended under a resource budget. Arrival declined by 1.40625 percentage points from initialization while final strict success increased by 22 cases. A device change and one training replicate limit interpretation. Compare all three exports on one device, report paired gains and losses and investigate the update-28 return excursion before drawing a conclusion about further fine-tuning. Keep update 10 as an intermediate observation.
