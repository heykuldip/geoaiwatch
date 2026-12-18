# A colorful blur

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/heykuldip/geoaiwatch/blob/2026-12-pixels-or-colors/posts/2026-12-pixels-or-colors/pixels_or_colors.ipynb) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25398931.svg)](https://doi.org/10.5281/zenodo.25398931)

Code and results for the [GeoAI Watch post](https://www.geoaiwatch.com/p/a-colorful-blur) of December 2026. At the four places of the [near-infrared post](../2026-11-near-infrared), it asks: when Fusion's 3 m pixels are averaged to Sentinel-2's 10 m, do six other Sentinel-2 bands, three red-edge, the broad near-infrared and two short-wave infrared, make up for the lost detail, and do they add less where Fusion keeps its 3 m pixels? Six models train from the same batches: Fusion's map-date image at 3 m (F3) or averaged over Sentinel-2's 10 m pixels (F10), alone, with Sentinel-2's four bands that match Fusion's (S4), or with those and the six others (S10). [`METHOD.md`](METHOD.md) has the full method, what was fixed in advance and in what order, the expectations and how each fared, and where each number in the post comes from.

Sentinel-2's values are each pixel's median over its views classified as clear in the 30 days before the map date, else the 60 or the 90 days, from the native Level-2A scenes of the [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu), each band at its own pixel size. The window and the mask come from the classification layer; a view with no value in a band is left out of that band's median, which is 0 where none remains (`METHOD.md`, *Amendment 2*). Fusion's image is the dataset's, gap-filled pixels included. `METHOD.md`'s *Limits* says what the averaged image isn't, and how the two sources' days and geometry differ.

## What's here

| Path | What it holds |
|---|---|
| `scripts/pixels_or_colors_design.py` | the design's values, fixed before any model trained |
| `scripts/s2_availability.py` | the count of clear views: lists CDSE's Level-2A items over each place, stores each kept item's classification layer, and counts clear views per pixel |
| `scripts/pixels_or_colors_fetch.py` | reads the ten band windows and each item's metadata from CDSE into a store outside git |
| `scripts/pixels_or_colors_build.py`, `scripts/pixels_or_colors_check.py` | the frames: Fusion at 3 m and averaged, the composite, its mask and the labels, with checks R1 to R9, among them second implementations of the composite, the averaged image and the boundary flags, compared at every pixel |
| `scripts/pixels_or_colors_train.py` | one fold and seed: the six models from one start, trained on the same batches, checks R10 to R13 as it runs |
| `scripts/pixels_or_colors_analysis.py` | the estimands from the 12 runs, the analysis parts of R12 to R14 |
| `scripts/pixels_or_colors_figures.py` | draws the four figures from the tables and one frame of the store, checking each value against a second file |
| `artifacts/availability/` | the count's tables: every item listed, the clear views by place, map date, window and quarter, and the count's audits |
| `runs/` | the tables below, the 12 runs' records, `expectations.json`, `audit.json`, the build's records and `inputs.sha256` (every dataset file read) |
| `figures/` | the post's four figures, and `figures.json`: the files the render read and wrote, with their SHA-256 |
| `pixels_or_colors.ipynb` | the post's numbers and figures 2 to 4 from the tables; it opens in Colab |
| `environment.yml` | the library versions the build, the runs and the figures used |
| `tests/test_pixels_or_colors_*.py`, `tests/pixels_or_colors_fixtures.py` (from the repository root) | the post's tests: the count, fetch, build, training, analysis and figures on small synthetic data, and every number in the post and `METHOD.md` against the tables |

## The tables

The tables are plain CSV and JSON in `runs/` and `artifacts/availability/`. [`TABLES.md`](TABLES.md) says what every column holds and how the values are averaged.

| File | One row per |
|---|---|
| `runs/cell_level.csv` | fold, seed, test quarter, model and epoch: the quarter's scores, its boundary and interior shares, its half, and its labeled pixels by window |
| `runs/fold_level.csv` | set, method, epoch, contrast and measure: the four fold values and their summary |
| `runs/boundary.csv` | test quarter: boundary and interior pixels by class, the boundary share and the half |
| `runs/coverage.csv` | test quarter and class: labeled pixels by window and by number of views |
| `runs/offsets.csv` | frame covered at every pixel, then place: the composite's apparent displacement from Fusion |
| `runs/analysis.txt` | the report: every estimand, sensitivity and expectation, as the analysis printed it |
| `artifacts/availability/windows.csv` | place, map date, window and quarter: the acquisitions and the share of pixels with a clear view |

## Start here

What each step of *Reproduce* needs, as measured for this release:

| Step | Needs | Took |
|---|---|---|
| 1. The numbers | a CPU and the repository; no imagery | seconds |
| 2. The rebuild, from the dataset to the analysis | the whole repository; a free CDSE account; the dataset's original archive for zones `48N`, `50N` and `52N` (about 66 GB to download) and `labels.zip` (1.4 GB); for the store, about 1.2 GiB of frames and band windows (882 MiB and 374 MiB, as `du -h` reports them), 1.6 MiB of classification windows and the count's per-pixel counts (8.2 MiB as first measured); and one CUDA GPU model for all 12 runs. Not measured: the archive's size once extracted, the environment, the ImageNet weights and the rebuilt models' weights | the count's reads, 12 minutes; the band fetch, 1 h 46 min as one job; the build, 16.5 minutes as one job, at most 8.4 GiB of memory as measured; each run, 44 to 46 minutes on an NVIDIA A100 80 GB, 9.09 GPU-hours for the 12, with at most 4.23 GiB of GPU memory as measured and 48 GiB of host memory requested, its use not measured; the analysis and the figures, seconds |

For step 1, any Python 3.11 will do, without PyTorch. Clone the repository at this post's release, and install it from the repository root:

```
git clone https://github.com/heykuldip/geoaiwatch
cd geoaiwatch
git switch --detach 2026-12-pixels-or-colors
python -m pip install -e ".[test]"
```

Then start Jupyter from the repository root or from this folder; the notebook finds the tables from either.

## Reproduce

From the repository root:

1. **The numbers,** from the tables, without imagery: run the notebook, or `pytest tests/test_pixels_or_colors_numbers.py`, which checks every number in the post and `METHOD.md` that comes from the results against the run's files. The notebook also draws figures 2 to 4 from the tables. Figure 1 needs a frame of the store, which step 2 builds; then, in a git checkout with a clean tree, `python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_figures.py --replace` redraws all four, checking every value it draws against a second file. It draws the release's results in `runs/`, with figure 1 from your rebuilt frame, which must match `runs/frames.sha256`; no command draws a rebuild's results in `runs/reproduction/`.
2. **The rebuild,** from the dataset and CDSE, with a GPU for the runs; it ends with the analysis's files, to compare with the release's. The build reads files of two earlier posts, the real-days post's `runs/inputs.sha256` and the near-infrared post's `artifacts/screen_result.json` and `runs/cell_level.csv`, so it needs the whole repository, not this folder alone.
   - **The environment.** `conda env create -f posts/2026-12-pixels-or-colors/environment.yml`, then `conda activate geoaiwatch-pixels-or-colors`, then `python -m pip install -e ".[test]"` from the repository root. It pins the versions the build, the runs and the figures used.
   - **Credentials.** Make S3 keys for your free CDSE account and set `CDSE_S3_KEY` and `CDSE_S3_SECRET`; the scripts read them from the environment and write them nowhere. The band windows and frames aren't redistributed, so the rebuild reads them again.
   - **The data.** From the [TUM record](https://mediatum.ub.tum.de/1650201), download the original archive's zones `48N`, `50N` and `52N` (`planet.48N.zip`, `planet.50N.zip` and `planet.52N.zip`, about 66 GB) and `labels.zip` (1.4 GB). Extract them, set `DEN_HOME` to the folder that holds `planet/`, as the root README's *Data* says, and keep `labels.zip` in that folder as downloaded: the build compares the 12 labels of January to March 2018 with their members of the archive, whose SHA-512 it checks against the record's. `runs/inputs.sha256` lists the dataset files the build reads, by their paths under `DEN_HOME`. The network's encoder starts from ImageNet weights, which PyTorch downloads on first use, so the machine that trains needs internet access once, or those weights already in its cache.
   - **A branch, and a commit after each step.** Each step stops unless the checkout is clean, at its start and again before it writes, and the runs and the analysis also stop unless the records they read are committed. So work on a branch from the release, `git switch -c rebuild 2026-12-pixels-or-colors`, and commit each step's outputs before the next. The count's two steps, the band fetch and the build write over the release's files in their places, so `git diff 2026-12-pixels-or-colors -- <path>` compares a rebuilt file with the release's; their audits record the time and commit, so they differ. The runs and the analysis write to `runs/reproduction/` and stop rather than overwrite a file there. The commands below run from the repository root after `P=posts/2026-12-pixels-or-colors` in the shell.
   - **The count.** `python $P/scripts/s2_availability.py fetch` lists CDSE's Level-2A items over each place and stores each kept item's classification window in `data/pixels-or-colors/`; a window already stored isn't read again. If it reports failed items, which `items.csv` lists, run `git restore $P/artifacts/availability`, then run it again before committing; the windows it stored are kept. Then check `items.csv` at once: the band fetch and the build both need it byte for byte as released, and the fetch writes it from CDSE's whole listing over the four places, items the build doesn't use included. `sha256sum $P/artifacts/availability/items.csv` should print the SHA-256 that `ITEMS_CSV_SHA256` gives in `$P/scripts/pixels_or_colors_design.py`, and `git diff 2026-12-pixels-or-colors -- $P/artifacts/availability/items.csv` should print nothing. A difference means CDSE's listing, or what it says of an item, isn't what it was at the release: an item added, removed, reprocessed or moved, for example. If every line that differs is an item the release didn't keep (`kept` is `False` in the release's `items.csv`), the windows the build uses are the same: run `git restore $P/artifacts/availability`, which puts the release's listing back with nothing to commit and keeps the windows stored in `data/`, then go on to `count`, which checks every stored window against the release's SHA-256. That was so on 18 December 2026, when CDSE's listing no longer held an earlier processing of one Fengcheng scene that the release lists but doesn't keep. If a line for a kept item differs, the band fetch and the build will each stop at check R2, which no flag skips, and this code can't rebuild past it; the release's tables stay what the post reports, and step 1 checks them. If the file matches, commit: `git add $P/artifacts/availability && git commit -q -m "the count's fetch"`. Then `python $P/scripts/s2_availability.py count`, and the same commit with another message.
   - **The band fetch.** `python $P/scripts/pixels_or_colors_fetch.py` reads the ten band windows and each item's metadata into the store; a window stored already is read again and must equal the stored one. If it reports failed items, which `runs/bands.csv` lists, run `git restore $P/runs/bands.csv $P/runs/fetch_audit.json`, then run it again, which reads every window again. Commit `$P/runs/bands.csv` and `$P/runs/fetch_audit.json`.
   - **The build.** `python $P/scripts/pixels_or_colors_build.py --without-plan --check-inputs` checks the inputs without building; without `--check-inputs` it builds the frames in `data/pixels-or-colors/frames/` and writes the build's seven records to `runs/`. The plan isn't published, so a rebuild runs with `--without-plan` and records that. Commit the seven: `git add $P/runs/{inputs.sha256,frames.sha256,build_audit.json,coverage.csv,classification_by_class.csv,boundary.csv,offsets.csv}`, then `git commit`. `git diff 2026-12-pixels-or-colors -- $P/runs/frames.sha256` should print nothing.
   - **The runs.** `python $P/scripts/pixels_or_colors_train.py --fold NW --seed 0 --without-plan --expect-gpu "NVIDIA A100-SXM4-80GB"`, and so for each fold (NW, NE, SW, SE) and seed (0, 1, 2). Run all 12 on one GPU model, named in `--expect-gpu` as PyTorch reports it, since the analysis refuses runs from more than one. Each record goes to `runs/reproduction/`, and the weights to `data/pixels-or-colors/models/reproduction/`, which aren't published. A run stops if the commit changes while it trains, so commit nothing while a run is training; when all 12 have finished, `git add $P/runs/reproduction/*_s[0-2].json`, then `git commit`.
   - **The analysis.** `python $P/scripts/pixels_or_colors_analysis.py --without-plan` reads the build's records in `runs/` and the 12 records in `runs/reproduction/`, and writes its five files to `runs/reproduction/`: `cell_level.csv`, `fold_level.csv`, `analysis.txt`, `expectations.json` and `audit.json`. Compare them with the release's, for example `diff $P/runs/analysis.txt $P/runs/reproduction/analysis.txt`. One GPU operation isn't deterministic, so a rerun isn't guaranteed to reproduce the committed weights or scores exactly.

   In a copy without git, such as the release archive, add `--without-git` to every step but the figures, which need a git checkout; there are then no commits to make.

To cite this post's code and results: Atwal, K. S. (2026). *geoaiwatch: code and results for the GeoAI Watch posts* (version 2026-12-pixels-or-colors). Zenodo. https://doi.org/10.5281/zenodo.25398931

Contains modified Copernicus Sentinel data 2017–2019.

Computing resources were provided by the Office of Research Computing at George Mason University (https://orc.gmu.edu).
