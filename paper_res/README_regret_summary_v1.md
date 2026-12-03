# Approved Figure 3: regret summary v1

`plots/regret_summary_T0.1_v1.pdf` is the approved horizontal-label revision.
Success rate (%) and Regret are shared horizontal column headings. Cube, Ball,
and Duck are horizontal row labels. Original model colors, numeric values, and
interval endpoints are preserved. Model names/order follow M0 Kamino, M1 Stiff
MuJoCo, M2 MuJoCo, M3 ComFreeV2, M4 ComFree, and M5 XPBD.

Regenerate from the repository root, using the plotting dependencies already
pinned in `experiments/paper_figures_v1/requirements_v1.txt` and Liberation Serif:

```sh
python experiments/plot_paper_results_v1.py --figure regret --output-dir /tmp/figure3-v1
```

Existing outputs require `--overwrite`. The original unversioned image and the
two previously approved sweep PDFs/modules are unchanged. This publication
contains Figure 3 only; other remaining figures are still local previews.

The frozen snapshot `figure_sources_v1/regret_summary_T0.1_v1.json` preserves all
54 cells at T=0.1: three objects, six models, three hand geometries, 30 episodes
per cell. Both success and regret are plotted, giving 108 point estimates.
Success intervals are the original 95% Wilson intervals. Regret means and bounds
are the original pooled analyzed-step 95% Student-t reference intervals, which
must not be interpreted as independent-episode uncertainty. Every cell mean at
this temperature reconciles to the supplied step-weighted episode summaries.
Source CSV hashes, PDF hash, physical size, embedded fonts, and visual/export
checks are recorded in the snapshot and companion manifest. The standalone
renderer was verified to reproduce the approved PNG pixel for pixel.

The PDF is designed at 180 x 132 mm. At publication layout size, preserve readable
type; the existing 0.5-textwidth inclusion would substantially shrink it.
This upload adds the versioned PDF; it does not change manuscript references.

The scientific-visualization skill informed layout and export checks. Software
reference: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026).
Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents.
arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065
