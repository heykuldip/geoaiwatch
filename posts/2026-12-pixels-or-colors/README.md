# A colorful blur

[Open in Colab badge and DOI badge, after G2 and the release]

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
| 2. Everything | a free CDSE account; the dataset's original archive for zones `48N`, `50N` and `52N` and `labels.zip`; about 1.2 GiB for the store (882 MiB of frames and 374 MiB of band windows, as `du -h` reports them); and one CUDA GPU model for all 12 runs | the count's reads, 12 minutes; the band fetch, 1 h 46 min as one job; the build, 16.5 minutes as one job, at most 8.4 GiB of memory as measured; each run, 44 to 46 minutes on an NVIDIA A100 80 GB, 9.09 GPU-hours for the 12, with at most 4.23 GiB of GPU memory and 48 GiB of host memory requested; the analysis and the figures, seconds |

For step 1, any Python 3.11 will do, without PyTorch. From the repository root:

```
python -m pip install -e ".[test]"
```

## Reproduce

From the repository root:

1. **The numbers,** from the tables, without imagery: run the notebook, or `pytest tests/test_pixels_or_colors_numbers.py`, which checks every number in the post and `METHOD.md` that comes from the results against the run's files. The notebook also draws figures 2 to 4 from the tables. Figure 1 needs a frame of the store, which step 2 builds; then, in a git checkout with a clean tree, `python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_figures.py --replace` redraws all four, checking every value it draws against a second file.
2. **Everything,** from the dataset and CDSE, with a GPU for the runs.
   - **Credentials.** Make S3 keys for your free CDSE account and set `CDSE_S3_KEY` and `CDSE_S3_SECRET`; the scripts read them from the environment and write them nowhere. The band windows and frames aren't redistributed, so the rebuild reads them again.
   - **The data.** From the [TUM record](https://mediatum.ub.tum.de/1650201), download the original archive's zones `48N`, `50N` and `52N` and `labels.zip`, extract them, and set `DEN_HOME` to the folder that holds `planet/`, as the root README's *Data* says; `runs/inputs.sha256` lists the dataset files the build reads, by their paths under `DEN_HOME`.
   - **A branch without the outputs.** Every script writes only if every check passes. The runs and the analysis refuse to overwrite their outputs, and the fetch checks windows it has already stored again without reading them; [the count's and the build's behavior, verified at G3]. Work on a branch from the release with the build's, the runs' and the analysis's outputs removed and committed: [the commands, verified on an export at G3].
   - **The count and the fetch.** `python posts/2026-12-pixels-or-colors/scripts/s2_availability.py fetch`, then `... s2_availability.py count`; then `python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_fetch.py`. CDSE's catalogue can change over time; the build checks every item and band it reads against the committed tables, and stops if one differs.
   - **The build.** `python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_build.py --without-plan --check-inputs` checks the inputs without building; without `--check-inputs` it builds the store in `data/pixels-or-colors/frames/` and the build's records. The plan isn't published, so a rebuild runs with `--without-plan` and records that. Its `frames.sha256` should equal the release's.
   - **The runs.** `python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_train.py --fold NW --seed 0 --without-plan --expect-gpu "NVIDIA A100-SXM4-80GB"`, and so for each fold (NW, NE, SW, SE) and seed (0, 1, 2), all 12 on one GPU model; the records go to `runs/reproduction/`. The weights aren't published.
   - **The analysis.** `python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_analysis.py --without-plan` reads `runs/reproduction/` and writes its tables there, to compare with the release's. One GPU operation isn't deterministic, so a rerun isn't guaranteed to reproduce the committed weights or scores exactly.

   In a copy without git, such as the release archive, add `--without-git` to every step but the figures, which need a git checkout.

`environment.yml` pins the versions the build, the runs and the figures used: `conda env create -f posts/2026-12-pixels-or-colors/environment.yml`.

To cite this post's code and results: Atwal, K. S. (2026). *geoaiwatch: code and results for the GeoAI Watch posts* (version [tag]). Zenodo. [DOI]

Contains modified Copernicus Sentinel data 2017–2019.

Computing resources were provided by the Office of Research Computing at George Mason University (https://orc.gmu.edu).
