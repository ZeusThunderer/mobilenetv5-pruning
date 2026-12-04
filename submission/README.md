# MobileNetV5 pruning measurements

[Отчёт](report.pdf) · [Слайды](slides.pdf) · [PowerPoint](slides.pptx)

The Russian report and slides share the same source measurements. Accuracy is top-1 on the
10,000-image tuning holdout. Compression is the number of Conv/Linear weights divided by their
nonzero count. The official ImageNet validation split is reserved for final evaluation.

| Figure | Data | What was measured |
|---|---|---|
| [Accuracy vs compression](figures/accuracy.png) | [Trajectory](data/trajectory.csv) | Dense checkpoint at step 150000, early run through step 420000, and one endpoint per accepted production cycle. |
| [Calendar progress](figures/pace.png) | [Trajectory](data/trajectory.csv), [48-hour interval](data/december_window.json) | Accepted counts against wall-clock time, including failed attempts. The lower panel expands the difference between cycles 315 and 327. |
| [Signed linearity](figures/linearity.png) | [Frozen-weight test](data/linearity.csv), [same-batch check](data/matched_train.csv) | First-order predicted and observed loss changes for the two signs. The first experiment scores smoothed holdout CE at step 189000. The separate same-batch experiment uses 4096 training images. |
| [Single-cut recovery](figures/single-cut.png) | [Holdout history](data/single_cut.csv) | A single cut at step 151000 and the dense training continuation from the same starting checkpoint. |

Production records without a calendar timestamp can enter the accuracy figure only. Failed branches
and provisional endpoints do not enter the accepted series. The measurements contain aggregate
counts and metrics only.

## Rebuild

From the repository root, use the project environment for the figures. Pandoc, LuaLaTeX, Beamer and
the DejaVu fonts are also required for the document exports.

```bash
source scripts/env.sh
uv run python submission/figures.py
uv run python submission/build.py
```

The Markdown sources carry the narrative and the build fills the result fields from the CSV.
To update the tables from the original run artifacts, pass their local directories to
`submission/export_measurements.py --campaign … --runs … --diagnostics …`, then build with
`--date` set to the date of the accepted snapshot. Use `--through-cycle N` to reproduce an
earlier accepted endpoint. The December 18 edition also includes `data/defense_window.json`
with the two accepted endpoints, elapsed calendar hours and net removals over the allocation.
