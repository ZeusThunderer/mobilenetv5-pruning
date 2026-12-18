# Defense package · December 18, 2026

[Отчёт](report.pdf) · [Слайды](slides.pdf) · [PowerPoint](slides.pptx) · [Интерактивная страница](explorer.html)
· [Подготовка к защите](questions.pdf)

The 12-slide talk is designed for about ten minutes. The PowerPoint notes contain the full
Russian script, from the introduction to the closing. The presentation PDF shows just the slides.
The 50-page report follows the research question from the network and first-order approximation
through two early runs at similar compression, the tests of that approximation, alternative methods
and the final comparison. Its linked contents lead to the conclusions on page 35, the proposed
controlled experiment on page 36 and four technical appendices from page 38.
The report uses tuning holdout results through December 18. The most compressed checkpoint
that passed the full rule is step 1,503,500. See [the three readings and model SHA-256](data/defense/endpoint.json).
The personal [rehearsal guide](questions.pdf) stays outside the instructor archive. Its first
page sets out the timing, pages 2–7 reproduce the PowerPoint notes with slide start times, and
pages 8–10 cover 17 likely questions. The timing plan and answers live in [questions.md](defense/questions.md).
Each line starting with `> ` in [slides.md](defense/slides.md) is a paragraph spoken aloud.

## Read the evidence

| Question | Public aggregate data |
|---|---|
| How did the dense network and initial pruning attempt perform? | [Dense log](data/defense/dense.csv), [early attempt](data/defense/early.csv), [single-cut recovery](data/single_cut.csv) |
| What did the first-order model predict? | [Training-gradient scores vs smoothed holdout CE](data/linearity.csv), [same-batch experiment](data/matched_train.csv) |
| How reproducible was the choice of coordinates at C386? | [Sign counts](data/defense/gradient-signs.csv), [selection overlap](data/defense/gradient-cut-overlap.csv), [moving and fixed gradients](data/defense/live-gradient-window.csv) |
| Did the first step after defrost need damping? | [Moments by sampled cohort](data/defense/return-moments.csv), [event responses](data/defense/event-linearity.csv), [paired ablation](data/defense/return-ablation.csv) |
| What changed in evaluation? | [C393 LR comparison](data/defense/c393_lr_comparison.csv), [repeatability](data/defense/holdout-repeatability.csv) |
| Which endpoints passed? | [Dense and C1–450](data/defense/signed.csv), [matched terminal stages](data/defense/pairs.csv), [separate LAMP windows](data/defense/lamp.csv), [hybrid decisions](data/defense/decisions.csv), [observations](data/defense/holdout.csv), [physical cuts](data/defense/cuts.csv) |
| What happened overnight on December 16–17? | [91 phases](data/defense/blocks.csv), [time by phase and outcome](data/defense/night.json) |
| Which connections disappeared? | [283 tensors at four endpoints](data/defense/masks.csv), [C450 to intermediate H](data/defense/connectivity.csv) |

Step H is 1,319,750. The 309 new empty projection inputs at H and 323 at the selected checkpoint
refer to different endpoints. A projection input is a column in one flattened weight matrix.
For the overnight replay, group the nonempty attempt IDs and keep only the last phase per attempt.
An incomplete window never earns credit. The explorer shows both counts separately. In decisions.csv
the `live` field belongs to the proposed branch and `confirmed_live` to the accepted history.
Unix timestamps are in seconds. Accuracy is stored as a fraction except for explicitly named pp fields.

## Design and type

The report and deck follow the [AI Talent Hub programme](https://ai.itmo.ru/) and its
[community page](https://ai.itmo.ru/about). The AI Talent Hub wordmark is the header SVG
from the community page. The Russian [ИТМО mark](https://static.tildacdn.com/tild3038-3462-4339-b631-623639333631/_3.svg)
comes from the same header. Both are stored in [brand/](defense/brand/) for offline printing.
The orange dot pattern is a decorative illustration. The report uses numbered sections.
Both documents use open layouts for equations, comparisons and figures.

The PDFs include the glyphs required for viewing on other machines. PowerPoint uses the installed
TT Interphases Pro Regular and Helvetica Monospaced W1G Regular fonts. For the same typography at
build time, set `AITH_FONT_DIR` to a directory containing `TT-Interphases-Pro-Regular.otf` and
`HelveticaMonospacedW1G-Rg.otf`, or install the fonts where Matplotlib can find them. On WSL
the directory for fonts installed for one Windows user is usually
`/mnt/c/Users/<user>/AppData/Local/Microsoft/Windows/Fonts`. The repository does not include
standalone font files. Rebuilding without these fonts uses Liberation Sans and Liberation Mono.

## Build locally

The frozen narrative and plots are [report.md](defense/report.md), [cover](defense/cover.html),
[slides.md](defense/slides.md) and [plots.py](defense/plots.py). The source inside each slide block
contains its section, heading, introduction, evidence, interpretation and speaker notes. The Python renderer builds
editable text and embedded figure images, and exports a PDF from the same layout. The figure PNGs
and all CSVs remain available for editing. No external service is contacted during rendering.

Use the project environment for NumPy, pandas, matplotlib and Pillow. For the documents also install
Pandoc, DejaVu Sans, Liberation Sans, Liberation Mono and Latin Modern Math. The extra packages below can live
in a separate environment. On a machine with a Playwright-compatible Chromium binary set
`CHROMIUM` to the full executable path or run the install command once.

```bash
source scripts/env.sh
uv run python submission/defense/plots.py
uv run python submission/defense/explorer.py
uv run --with python-pptx --with playwright playwright install chromium
uv run --with python-pptx --with playwright python submission/build.py
uv run --with playwright python submission/defense/check_browser.py
uv run pytest -q tests/test_defense_snapshot.py
uv run python submission/defense/package.py --output /tmp/mobilenetv5-defense.zip
```

The first two commands can also be run alone. The combined build performs both before rendering.
The optional [collector](defense/collect.py) expects the original private run directories, historical
December diagnostics and two trusted model files. It is unnecessary for the public rebuild.
On the original stopped campaign, `uv run python submission/defense/collect.py --masks` verifies
the two file digests, scans nonzero coordinates and refreshes the aggregate CSVs. Model weights,
image samples, local paths and per-image predictions are excluded from this package.

The old files directly under this directory named `report.md`, `slides.md`, `figures.py` and the
TeX headers support dated snapshots from the earlier signed run. The December 18 sources are in
[defense/](defense/). The scheduled official evaluation writes a separate result and never
regenerates or publishes the documents.
