# Approved paper figures v1

The following files are additions. The original plotting script, plots and manuscript references are retained.

- `paper_res/plots/contact_param_sweep_v1.pdf`: approved compact 2x2 contact sweep, with uniform thin pure-white rectangular outlines overlaid with fine black dashes at nominal settings.
- `paper_res/plots/period_sweep_heatmaps_v1.pdf`: approved 5x2 Sync/Async heatmaps, with the existing manuscript plus/minus values and Sync AUC below minimum cost in the left panels.
- `experiments/plot_paper_results_v1.py`: entry point for the approved figures.
- `experiments/paper_figures_v1/`: versioned rendering modules and pinned plotting dependencies.
- `paper_res/figure_sources_v1/`: audited contact-sweep values, period-sweep audit and preserved manuscript uncertainty displays.

## Regenerate

Use Python with Liberation Serif installed (for example, the Linux `fonts-liberation` package). Install the plotting dependencies in your chosen environment:

```sh
python -m pip install -r experiments/paper_figures_v1/requirements_v1.txt
python experiments/plot_paper_results_v1.py --output-dir /tmp/paper-figures-v1
```

The output directory receives PDFs, PNG previews, provenance manifests and caption notes. Use `--figure contact`, `--figure period`, or `--figure regret` for one approved figure. The default output directory is `paper_res/plots`; existing v1 outputs require `--overwrite`. The script never overwrites original unversioned figures.

The approved Figure 3 addition is `plots/regret_summary_T0.1_v1.pdf`, with shared
horizontal column headings and horizontal object row labels. Its standalone
renderer and data definitions are described in [README_regret_summary_v1.md](README_regret_summary_v1.md).

## Data and interpretation

The approved source commit is `7f54bdf5b439eb8d4d8738dd8308c87b98acec18` in this repository. Contact panels retain all 900 audited sampled regret values in their original equal-width parameter cells and linear blue scale. The contact snapshot records source row numbers and the original CSV Git blob SHA.

Period panels read the existing `paper_res/Sync_period_sweep_summary.csv` and `paper_res/Async_period_sweep_summary.csv`, retaining 1990 plotted sampled costs. CSV hashes are checked after CRLF-to-LF normalization. Both columns use the identical Sync-derived real-time staircase. Sync AUC integrates the longest feasible sampled horizon over physical frequency (Hz*s); it is distinct from the geometric area under the plotted cell-edge staircase. The displayed plus/minus values are preserved from the existing manuscript, as requested, without assigning an unverified SE, SD or confidence-interval interpretation.

Matplotlib, SciencePlots and the Panda Scientific-Visualization layout/export guidance were used. Layout, rendered data and appearance were checked against the user-approved previews before publication.
