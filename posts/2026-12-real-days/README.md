# Back in the days

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/heykuldip/geoaiwatch/blob/2026-12-real-days/posts/2026-12-real-days/real_days.ipynb) [DOI badge: at release]

Code and results for the [GeoAI Watch post](https://www.geoaiwatch.com/p/[slug]) of December 2026. At the four places of the [near-infrared post](../2026-11-near-infrared), it asks whether a history of real observations improves that post's land-cover model beyond the image of the label date, and how the gain changes as older months are added. Four models train from the same batches: the label-date image alone, and with monthly composites of the fully-actual days, as the [gap-filling post](../2026-11-gap-filling) counted them, from one, two or three 30-day blocks before it. [`METHOD.md`](METHOD.md) has the full method, what was fixed in advance and in what order, the expectations and how each fared, and where each number in the post comes from.

## What's here

| Path | What it holds |
|---|---|
| `scripts/real_days_design.py` | the values fixed before any composite was built or any model trained |
| `scripts/real_days_build.py` | the composites: reads the four places' 700 days once, checks R1 to R7, and writes the store and the build's records |
| `scripts/real_days_train.py` | one fold and seed: the four models from one start, trained on the same batches, checks R8 to R10 as it runs |
| `scripts/real_days_analysis.py` | the estimands from the 12 runs, checks R10 to R12 |
| `scripts/real_days_seed_spread.py` | the spread across seeds within each fold, written after the results |
| `scripts/real_days_figures.py` | draws the four figures from the tables and one frame of the store, checking each value against a second file |
| `scripts/real_days_frame.py` | fetches figure 1's inputs from the TUM record, each checked against `runs/inputs.sha256`, and rebuilds its frame of the store, kept only if it matches `runs/composites.sha256` |
| `runs/` | the tables below, the 12 runs' records, `expectations.json`, `audit.json`, `inputs.sha256` (every dataset file read) and `composites.sha256` (the store's files) |
| `figures/` | the post's four figures, and `figures.json`: the files the render read and wrote, with their SHA-256 |
| `real_days.ipynb` | the post's numbers and figures 2 to 4 from the tables; optionally figure 1, its frame rebuilt from the dataset; it opens in Colab |
| `environment.yml` | the exact library versions |
| `tests/test_real_days_*.py`, `tests/real_days_fixtures.py` (from the repository root) | the post's tests: the build, training, analysis, seed spread, figures and frame script on small synthetic data, and every number in the post, `METHOD.md` and the notebook against the tables |

## The tables

The tables are plain CSV and JSON in `runs/`. [`TABLES.md`](TABLES.md) says what every column holds and how the values are averaged.

| File | One row per |
|---|---|
| `cell_level.csv` | fold, seed, test quarter, model and epoch: the quarter's coverage and label-date status, its scores and its confusion matrix |
| `fold_level.csv` | aggregation, set, epoch, contrast, measure and fold: the fold values and pooled status contrasts behind the score summaries |
| `coverage_by_class.csv` | block and class: labeled pixels with no fully-actual day in the block |
| `analysis.txt` | the report: every estimand, sensitivity and expectation, as the analysis printed it |
| `seed_spread.json` | contrast, fold and seed: the spread across seeds, computed after the results |

## Start here

Steps 1 and 2 need no GPU, PyTorch or Planet account. From the repository root, in the pinned environment:

```
conda env create -f posts/2026-12-real-days/environment.yml
conda activate geoaiwatch-real-days
python -m pip install -e ".[test]"
```

The `test` extra adds pytest, the notebook runner and the linter. Or open the notebook in Colab from the badge above, which installs what it needs.

## Reproduce

From the repository root:

1. **The numbers,** from the tables, without imagery: run the notebook's first part, or `pytest tests/test_real_days_numbers.py`, which checks every number in the post and `METHOD.md` that comes from the results against the run's files.
2. **The figures:** `python posts/2026-12-real-days/scripts/real_days_frame.py` reads figure 1's image, the PF-SR and PF-QA files of the 90 days before it, and its label from inside the [TUM record](https://mediatum.ub.tum.de/1650201)'s archives over FTP: 183 files, about 0.86 GB, each checked against `runs/inputs.sha256` and written under `DEN_HOME`. It then rebuilds that image's file of the store in `data/real-days/` with the build's own code and checks, and keeps it only if it matches `runs/composites.sha256`; `--list` shows what it would fetch. Then, in a git checkout with a clean tree, `python posts/2026-12-real-days/scripts/real_days_figures.py --replace` redraws all four. It checks every value it draws against a second file, and stops with nothing written if a check fails.
3. **Everything,** from the dataset, with a GPU for the runs: download the original archive's zones and the labels from the [TUM record](https://mediatum.ub.tum.de/1650201), as the root README's *Data* says, and set `DEN_HOME`. Then, in a git checkout with a clean tree, or with `--without-git` in a copy without git:
   - `python posts/2026-12-real-days/scripts/real_days_build.py --check-inputs` checks the files without building; `python posts/2026-12-real-days/scripts/real_days_build.py` builds the store in `data/real-days/`, about 5.1 GiB on disk, and the build's records. It took about 2 h 11 min as one job.
   - `python posts/2026-12-real-days/scripts/real_days_train.py --fold NW --seed 0 --without-plan`, and so for each fold (NW, NE, SW, SE) and seed (0, 1, 2). Each run took about 21 to 23 minutes by its own clock on an NVIDIA A100 80 GB, with at most 3.39 GiB of GPU memory; `--expect-gpu` names the GPU model, so that every run uses the same one. The weights go to `runs/models/`, which isn't published.
   - `python posts/2026-12-real-days/scripts/real_days_analysis.py --without-plan`, then `real_days_seed_spread.py` and `real_days_figures.py`.

   Every script writes only if every check passes. The build, each training run, the analysis and the seed spread refuse to overwrite their outputs, so move the committed ones aside first; the figures' script redraws its figures only with `--replace`. One GPU operation isn't deterministic, so a rerun isn't guaranteed to reproduce the committed weights or scores exactly.

`environment.yml` pins the versions the build, the runs and the figures used.

To cite this post's code and results: Atwal, K. S. (2026). *geoaiwatch: code and results for the GeoAI Watch posts* (version 2026-12-real-days). Zenodo. [DOI at release]

Computing resources were provided by the Office of Research Computing at George Mason University (https://orc.gmu.edu).
