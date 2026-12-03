# Success-rate sources v1

Approved four-panel layout: Cube MPC / Cube RL above, Ball MPC / Duck MPC below.

- PDF: `plots/sr_sources_T0.1_v1.pdf`
- Code: `../experiments/paper_figures_v1/sr_sources_v1.py`
- Frozen plotted data and audit: `figure_sources_v1/sr_sources_T0.1_v1.json`
- Coverage and per-seed training summaries are adjacent CSV files.

Reproduce from the repository root:

```bash
python experiments/plot_paper_results_v1.py --figure sources --output-dir /tmp/sr-sources-v1
```

Dependencies: Matplotlib 3.11.2, NumPy 2.5.5, SciencePlots 2.2.2, pypdf 7.2.0; Liberation Serif. The renderer shares Figure 3 style and export validation. PDF timestamps can differ on regeneration.

The 109 displayed points comprise 94 verified evaluation estimates and 15 training-model statistics. All 210 structural slots remain in the coverage table. Missing measurements are dashes below the axes, not zero. RL uses high geometry only; M0 is excluded; M1 uses retrained policies, ComFree historical policies, and Multi-model has a separate Mixed group. XPBD PGK was not run.

RL own-model means terminal-window training SR, using the last 50 accepted PPO updates per endpoint and mean/sample SD across three training seeds. Policies change within that window; this is not independent evaluation of one frozen checkpoint. Mixed retains the source equal-five-model estimator. Kamino results aggregate three endpoint seeds; hardware uses one selected actor per group and 20 fixed goals. Actor-specific Kamino results and hashes are preserved in the JSON and coverage CSV. These group-level summaries are not a matched-checkpoint three-environment experiment.

MPC uses T=0.1 and 30 episodes per simulation cell; supplied Cube hardware has 12 trials per cell. Ball/Duck hardware is unavailable. M0 planning and evaluation already share the Kamino backend: those observations appear once in the Kamino slot. Separate own-model evaluations matching both backend and geometry were not supplied; the blank slots do not imply that M0 has no same-backend observations.

Geometry markers and colors match the approved Figure 3. Half-filled / solid / hollow markers identify own-model / Kamino / hardware. Error bars are sample SD for RL training and Kamino, and 95% Wilson reference intervals for MPC and hardware. Protocols differ and do not establish a controlled MPC-versus-RL ranking.

The full caption and accessible description are adjacent to the PDF. No new experiments were run. The original unversioned assets and all other v1 figures are retained.

Scientific-visualization skill provenance and its software reference are retained in the frozen JSON audit.
