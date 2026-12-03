# Back in the days

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/heykuldip/geoaiwatch/blob/2026-12-real-days/posts/2026-12-real-days/real_days.ipynb) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24793306.svg)](https://doi.org/10.5281/zenodo.24793306)

Code and results for the [GeoAI Watch post](https://www.geoaiwatch.com/p/back-in-the-days) of December 2026. At the four places of the [near-infrared post](../2026-11-near-infrared), it asks whether a history of real observations improves that post's land-cover model beyond the image of the label date, and how the gain changes as older months are added. Four models train from the same batches: the label-date image alone, and with monthly composites of the fully-actual days, as the [gap-filling post](../2026-11-gap-filling) counted them, from one, two or three 30-day blocks before it. [`METHOD.md`](METHOD.md) has the full method, what was fixed in advance and in what order, the expectations and how each fared, and where each number in the post comes from.

The label date is the date a label describes, not a cutoff for the information the inputs carry. Every model starts from the label-date image as the dataset gives it, gap-filled pixels included, and fully actual means not gap-filled by the quality file's test, not raw. Only the added history is limited to days before the label date, which reduces look-ahead without removing it; `METHOD.md`'s *Limits* says how later information can still reach the inputs.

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

What each step of *Reproduce* needs, as measured for this release:

| Step | Needs | Took |
|---|---|---|
| 1. The numbers | a CPU and the repository; no imagery | seconds |
| 2. The figures | a CPU, FTP access, 183 dataset files (about 0.86 GB) and about 3 GiB of memory to rebuild figure 1's frame | 8 to 10 minutes to download, under a minute to rebuild |
| 3. Everything | the original archive (about 66 GB of zones and 1.4 GB of labels), about 5.1 GiB for the store, and one CUDA GPU model for all 12 runs | the build, 2 h 11 min as one job, at most 9.3 GiB of memory as measured, the file cache likely included; each run, 21 to 23 minutes on an NVIDIA A100 80 GB, 4.36 GPU-hours for the 12, with at most 3.39 GiB of GPU memory and 32 GB of host memory requested; training holds the 84 frames in host memory, at least 6.9 GiB |

For steps 1 and 2, any Python 3.11 will do, without PyTorch. From the repository root:

```
python -m pip install -e ".[test]"
```

The `test` extra adds pytest, the notebook runner and the linter. Or open the notebook in Colab from the badge above, which installs what it needs. For step 3, use the pinned environment, which adds PyTorch for CUDA 12.4:

```
conda env create -f posts/2026-12-real-days/environment.yml
conda activate geoaiwatch-real-days
python -m pip install -e ".[test]"
```

## Reproduce

From the repository root:

1. **The numbers,** from the tables, without imagery: run the notebook's first part, or `pytest tests/test_real_days_numbers.py`, which checks every number in the post and `METHOD.md` that comes from the results against the run's files.
2. **The figures:** `python posts/2026-12-real-days/scripts/real_days_frame.py` reads figure 1's image, the PF-SR and PF-QA files of the 90 days before it, and its label from inside the [TUM record](https://mediatum.ub.tum.de/1650201)'s archives over FTP: 183 files, about 0.86 GB, each checked against `runs/inputs.sha256` and written under `DEN_HOME`, by default `data/DynamicEarthNet/` in the repository. It then rebuilds that image's file of the store in `data/real-days/` with the build's own code and checks, and keeps it only if it matches `runs/composites.sha256`. It needs FTP access to the TUM server, for `--list`, which shows what it would fetch, as well; with the record's archives already on disk, `--archives /path/to/folder` reads `planet.48N.zip` and `labels.zip` from that folder instead. A file already under `DEN_HOME` with the recorded SHA-256 isn't fetched again; one with another SHA-256 stops the script and is left as it is, so move it aside and run the script again. Then, in a git checkout with a clean tree, `python posts/2026-12-real-days/scripts/real_days_figures.py --replace` redraws all four. It checks every value it draws against a second file, and stops with nothing written if a check fails. The PNGs matched the committed ones byte for byte in the environment that drew them; with other library versions their bytes may differ, while the values they print are checked whatever the versions. For figures 2 to 4 alone, the notebook's first part draws them from the tables, without imagery.
3. **Everything,** from the dataset, with a GPU for the runs.
   - **The data.** From the [TUM record](https://mediatum.ub.tum.de/1650201), download the original archive's zones `48N`, `50N` and `52N` (`planet.48N.zip`, `planet.50N.zip` and `planet.52N.zip`, about 66 GB) and `labels.zip` (1.4 GB); the compressed video release has no quality files. Extract them and set `DEN_HOME` to the folder that holds `planet/`, as the root README's *Data* says; `runs/inputs.sha256` lists the 5,684 files the build reads, by their paths under `DEN_HOME`. The network's encoder starts from ImageNet weights, which PyTorch downloads on first use, so the machine that trains needs internet access once, or those weights already in its cache.
   - **A branch without the outputs.** Every script writes only if every check passes, and each refuses to overwrite its outputs, and in a git checkout each stage needs the outputs of the one before it committed. So work on a branch from the release, with the outputs removed and committed. Start from a clean checkout of the release; a separate clone is simplest. If you reuse step 2's checkout, its redraw changed the tracked figures and `figures/figures.json`, which records the commit it ran at, so copy out any redrawn figures you want to keep, then restore them and move aside the store:

     ```
     git restore posts/2026-12-real-days/figures      # only if step 2 redrew them
     git switch -c rerun 2026-12-real-days
     mv data/real-days data/real-days-step2      # only if step 2 made it
     cd posts/2026-12-real-days/runs
     git rm -q inputs.sha256 composites.sha256 composite_audit.json coverage_by_class.csv \
       *_s[0-2].json cell_level.csv fold_level.csv analysis.txt expectations.json audit.json seed_spread.json
     cd ../../.. && git commit -q -m "without the outputs"
     git status --short --untracked-files=no          # should print nothing
     ```

   - **The build.** `python posts/2026-12-real-days/scripts/real_days_build.py --check-inputs` checks the files without building; `python posts/2026-12-real-days/scripts/real_days_build.py` builds the store in `data/real-days/`, about 5.1 GiB, and the build's four records. Commit them: `git add posts/2026-12-real-days/runs/{inputs.sha256,composites.sha256,composite_audit.json,coverage_by_class.csv}` and `git commit -q -m "the build"`. Its `composites.sha256` should equal the release's.
   - **The runs.** `python posts/2026-12-real-days/scripts/real_days_train.py --fold NW --seed 0 --without-plan --expect-gpu "NVIDIA A100-SXM4-80GB"`, and so for each fold (NW, NE, SW, SE) and seed (0, 1, 2). Run all 12 on one GPU model, named in `--expect-gpu` as PyTorch reports it, since the analysis refuses runs from more than one. The weights go to `runs/models/`, which isn't published. Commit the 12 records: `git add posts/2026-12-real-days/runs/*_s[0-2].json` and `git commit -q -m "the runs"`.
   - **The analysis.** `python posts/2026-12-real-days/scripts/real_days_analysis.py --without-plan`; commit its five files (`git add posts/2026-12-real-days/runs/{cell_level.csv,fold_level.csv,analysis.txt,expectations.json,audit.json}`); then `python posts/2026-12-real-days/scripts/real_days_seed_spread.py`, and commit `seed_spread.json`. These tables are the rerun's result: `git diff 2026-12-real-days -- posts/2026-12-real-days/runs` compares them with the release's. One GPU operation isn't deterministic, so a rerun isn't guaranteed to reproduce the committed weights or scores exactly.
   - **The figures** of the post: `real_days_figures.py` checks that the values it would print are the post's, so after a rerun it stops if any differs, even in the last rounded digit. That by itself isn't a failed rerun. To redraw the published figures, use step 2 in a checkout of the release.

   In a copy without git, such as the release archive, add `--without-git` to the build, the runs, the analysis and the seed spread, and move their committed outputs aside instead of removing them in git; the figures' script needs a git checkout.

`environment.yml` pins the versions the build, the runs and the figures used.

To cite this post's code and results: Atwal, K. S. (2026). *geoaiwatch: code and results for the GeoAI Watch posts* (version 2026-12-real-days). Zenodo. https://doi.org/10.5281/zenodo.24793306

Computing resources were provided by the Office of Research Computing at George Mason University (https://orc.gmu.edu).
