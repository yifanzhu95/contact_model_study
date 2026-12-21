# Training architecture and C6 contract

This guide uses paper IDs except for fields read directly from code. The [ID table](../README.md#which-model-is-which) also explains why the evaluation backend is called M5 in saved files.

## From command to update

| Layer | Entry points relative to the release root | Responsibility |
| --- | --- | --- |
| Selection | `scripts/rl.py`, `src/support/release_inputs.py`, `provenance/experiment_registry.csv` | Select the model, arm, seed and spec. Validate the selected actor or committed pair. Copy flat-import modules to a clean run directory. |
| Initialization | `src/training/run.py`, `src/profiles/stiff/run_runtime.py`, `src/multi/run_mixed.py` | Set random seeds, initialize Warp, install calibration, build the environment and override the inherited PPO base. |
| Task and simulation | `src/native/ContactModelStudy/Tasks/LeapReorient.py`, `Utils/ContactModelPresets.py`, `Simulators/` within that package | Resolve the scene, native backend, success test, state, control and simulation stepping. |
| Interaction | `src/environments/goal_env.py`, `masked_goal_env.py`, `recipe_env.py`, `action_interface_v2.py` | Select initial states and goals, maintain three frames of history, decode actions and account for ordinary and technical endings. |
| Reward | `src/environments/hold_env.py` → `feedback`, `recipe_env.py` → `Env.step` | Compute the base reward. Apply the selected recipe's scaling and optional adjustments. The G profile has its own wrapper. |
| Learning | `src/training/learning_monitor.py`, `train.py`, `train_v3.py` | Collect rollouts, call PPO, record learning statistics, commit the learner and visible world state, and export actors. |
| Validity and stopping | `src/training/local_transition_mask.py`, `runtime_mask.py`, `adaptive_stability.py`, `adaptive_runtime_hook.py` | Track valid controls and assess completed episodes. M1 and Mixed have additional guards. |
| Transfer | `src/evaluation/evaluate_recipe.py`, `src/environments/m5_graph.py` | Load a deterministic actor and its contract, run fixed cases and retain flags for each outcome. |

The runner inheritance chain starts at RSL-RL's `OnPolicyRunner`. `LearningRunner` adds logging and checkpoint bookkeeping. `train.Runner` adds the collection loop, update transaction and persistence. M1 uses a specialized `RuntimeRunner`. Mixed uses `MixedRunner` over the shared runtime runner and writes state per simulation pool. PPO optimization comes from RSL-RL. The local mask modifies transition processing, return computation and minibatch selection. See [code origins](CODE_ORIGINS.md) for the upstream boundaries.

The launcher copies modules in the order recorded in `launch.json`. M1 overlays `profiles/stiff`. G overlays `profiles/geometry` last. Single-backend ComFree uses the per-world mesh implementation from the stiff profile. Mixed can partition ComFree into homogeneous mesh pools. The overlay affects modules with the same filename. Inspect the staged hashes to identify the code used by a new run.

## Observation, action and task

The 70 g cube task uses 20 fixed absolute orientations, with quaternion order wxyz. The goal position is (0.020, 0.035, 0.085) m. Training uses rollout high/high geometry. Full geometry prepares the common starting states and supplies the independent evaluation world. The frozen bank has 4096 training states. The initial ±5 mm XY offset precedes settling. Each row contains joint and object state, control and actuator activation. A world advances through a seeded permutation of all 20 goals, one fixed goal per episode.

| Slice within a 53-value actor frame | Content |
| --- | --- |
| 0–15 | Hand joint positions in encoder order |
| 16–31 | Previous software target |
| 32–34 | Object position minus goal position, in world coordinates |
| 35–40 | Object orientation |
| 41–46 | Goal orientation |
| 47–52 | Relative orientation, goal rotation times transposed object rotation |

Rotation encoding concatenates the first two columns of each matrix. Three frames run from oldest to newest. Reset fills the history with the first observation. The actor takes 159 values. The critic takes the current 53, 16 joint velocities, 3 linear velocities, 3 world-frame angular velocities, mass and object friction, totaling 77. This overrides the earlier 73-value native observation profile.

The actor and critic use separate normalized MLPs with hidden widths 512, 512, 256 and ELU activations. The actor produces 16 latent means. During training it samples a diagonal Gaussian with 16 learned standard deviations initialized to 0.7 and bounded to [0.05, 1]. PPO evaluates the raw sample log probability. Evaluation uses the mean. The control decoder integrates `previous_target + 0.064 * tanh(raw_action)`, clips to actuator limits and passes the target through the calibrated dynamics. Each control spans 16 physics steps of 4 ms. One episode lasts at most 500 controls or 32 simulated seconds. A scripted actor includes normalization and expects assembled raw observations. Its output still needs the action decoder.

## R0 reward inside C6

Let `theta` be twice the arccosine of the clamped absolute normalized quaternion dot product. Let `d` be object-to-goal distance in meters, `v` the three linear velocities, `S` the strict-success indicator and `D` the drop indicator. All seven terms share one scale.

```text
r = 0.064 * (5 * clip(theta_before - theta_after, -0.05, 0.05)
             + 0.02 * (1 - D) - 0.5 * sum(abs(v))
             + 5 * S - 0.02 * theta_after - 20 * d^2 - 30 * D)
```

A drop occurs when the object center falls below z = 0. Strict success requires no drop, d < 0.02, 1 − dot² < 0.04 for unit quaternions and a combined six-component object velocity norm < 10. The velocity predicate uses the original mixed linear/angular norm. Each successful step contributes 0.32 from the success term alone. Success leaves the goal in place. There is no first-hit bonus or success termination in C6.

To change the reward, start with `hold_env.feedback` and both recipe wrappers. The base coefficients are implemented in code. Some JSON fields describe the design and are never read as live parameters. Preserve the current behavior in a test and assign a distinct recipe ID to a changed objective. Keep the evaluation definition fixed when comparing it to C6.

## Sampling, domain randomization and learning

- Each update attempts 8192 × 32 = 262,144 transitions. PPO uses Adam, five epochs, eight minibatches, discount 0.99, GAE lambda 0.95, clip 0.2, initial learning rate 0.001, adaptive target KL 0.01, entropy coefficient 0.003, clipped value loss with weight 1 and maximum gradient norm 1. Read the stage runner settings for exceptions.
- Nominal retains start and goal variation. P multiplies object mass and inertia by 0.6–1.4 and sliding friction by 0.1–1.9. `recipe_env.Core._settle` overrides the narrower generator range. G scales collision boxes by 0.95–1.05 and draws a separate common fingertip scale from nine levels. K changes contact parameters. The [November parameter note](technical_reference_20261130.txt) uses legacy IDs and records solver-specific meanings, actuator gains and friction values.
- Static physical draws use 2048 adjacent pairs in a 4096-row bank, repeated twice. Mesh IDs are drawn separately. Reset keeps physical domains fixed. G-only keeps P and K nominal. PG and PGK match P and G within seed. Compare `src/domains/domain_v1.py`, `g_only_bank_CPU.py`, `dr_adapter_v1.py`, `mesh_bank.py` and `m3_adapter.py` with the saved banks before changing any sampler.
- Mixed starts cold with 1640 stiff MuJoCo worlds and 1638 for each other training backend. Every update uses one actor, critic and optimizer. Each backend receives a subset of the common rows. XPBD uses PG and the other four use PGK. There is no model ID in the policy input. Reporting gives each backend weight 0.2.
- Ordinary drops remain in training. Invalid numerical transitions are tracked separately. Valid-prefix bootstrapping and masking limit propagation through GAE and PPO. The M1 runtime also masks both observation normalizers. All three M1 nominal parents use a 2% per-update exclusion limit. Their G, PG and PGK branches have no percentage limit. Mixed uses 2% across the whole rollout. The limit controls whether an update can proceed. It does not set a target exclusion rate. Inspect attempted, valid and excluded counts alongside returns. Exclusion can alter the effective domain distribution.
- Single-model plateau checks use 500 nominal or 300 DR updates, split into 50-update bins. Both the range and absolute fitted drift must be at most 0.01 for success rate and 0.02 for scaled return. The return scale is the larger of 1 and the absolute whole-window mean. Incomplete windows cannot pass. Mixed requires each backend to pass. A resource stop alone establishes no plateau.
