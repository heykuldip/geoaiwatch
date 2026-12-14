# The tables in `runs/` and `artifacts/availability/`

What each file holds, column by column. [`METHOD.md`](METHOD.md) says how they were made.

## Throughout

- **Places** are DynamicEarthNet's cube IDs: `6466_3380_13` Renshou, `6730_3430_13` Fengcheng, `6813_3313_13` Yangzhou, `7026_3201_13` Andong. **Dates** are ISO map dates, the first of a month, 2018-01-01 to 2019-12-01.
- **Folds** and **quarters** are `NW`, `NE`, `SW` and `SE`: fold `NW` holds out every frame's northwest quarter, so a test quarter's `quarter` equals its `fold`.
- **Models** (`arm`): `F3`, `F10`, `F3+S4`, `F10+S4`, `F3+S10`, `F10+S10`, as the README names them. **Seeds** are 0, 1 and 2; **epochs** 20, 40, 80 and 120.
- **Classes**, in this order: `agriculture`, `forest_veg`, `impervious`, `soil`, `water`. Scores are strict: a class absent from both the label and the prediction leaves IoU undefined, written `nan`.
- Numbers are written as Python writes them, unrounded; shares of pixels are fractions from 0 to 1.

## `runs/cell_level.csv`

One row per fold, seed, test quarter, model and epoch: 27,648 rows.

| Column | What it holds |
|---|---|
| `fold`, `seed`, `cube`, `date`, `quarter`, `arm`, `epoch` | the row's key |
| `miou`, `iou_<class>` | the quarter's mIoU over the five classes and each class's IoU |
| `share_boundary`, `share_interior` | the share of the quarter's boundary and interior pixels predicted as their labeled class |
| `n_labelled`, `n_boundary`, `n_interior`, `sup_<class>` | the quarter's labeled pixels, its boundary and interior pixels, and its labeled pixels by class |
| `boundary_share` | boundary pixels over labeled pixels, as an exact fraction `a/b` |
| `half`, `rank` | the quarter's heterogeneity half in its fold (`more` or `other`) and its rank by `boundary_share`, largest first |
| `covered_30` | whether every pixel of the quarter has a view classified as clear within the 30 days before the map date |
| `labelled_window_30`, `_60`, `_90`, `_none` | the quarter's labeled pixels by the shortest window holding a view classified as clear, or none |

The quarter's columns repeat in every row of the quarter.

## `runs/fold_level.csv`

One row per set, method, epoch, contrast and measure.

| Column | What it holds |
|---|---|
| `set` | `all` (384 test quarters) or `covered_30` (the 156 covered within 30 days) |
| `method` | `per quarter` (each quarter's contrast, averaged over seeds, then over the fold's quarters) or `pooled` (each fold and seed's confusion matrices summed over its quarters, then averaged over seeds) |
| `epoch`, `contrast` | the evaluation epoch, and a contrast as `METHOD.md` names it (`primary`, `pixels with S4`, …) or `arm <model>` for one model's own score |
| `measure` | `miou`, `iou:<class>`, `share_boundary`, `share_interior`, `regional` (the boundary share's contrast less the interior share's), or `halves:more`, `halves:other`, `halves:difference` |
| `NW`, `NE`, `SW`, `SE` | the four fold values |
| `n_<fold>`, `n_more_<fold>`, `n_other_<fold>`, `selected_<fold>` | the quarters each fold value rests on; for the halves, by half |
| `mean`, `min`, `max`, `sd`, `n_positive`, `n_negative`, `n_zero` | the summary of the four fold values; `sd` with divisor n − 1 |
| `assessable` | whether all four folds have a value |
| `threshold`, `practical`, `practical_<fold>` | 0.020, and whether a value reaches it in size |
| `support`, `left_out` | the pooled method's pixel supports, and quarters left out as undefined, if any |

## `runs/analysis.txt` and `runs/expectations.json`

`analysis.txt` is the analysis's report: every estimand, sensitivity and expectation, with the descriptive tables' summaries, as printed. `expectations.json` gives each expectation, its parts' contrasts, inequalities and unrounded values, each fold's value and sign, and the verdict.

## `runs/audit.json`

The analysis's checks, the code's commits and files, and the SHA-256 of every record it read, among them the 12 run records and the build's records.

## The runs: `runs/<fold>_s<seed>.json`

One per fold and seed. Each holds the settings, the GPU model and software, the six models' scores per test quarter at each evaluation epoch with their confusion matrices (of the quarter, of its boundary pixels and of its interior pixels), the training losses (`history`), the normalization statistics, the SHA-256 of the starting weights and of each model's final weights, and the SHA-256 of the build's records and every frame, which bind the run to the build.

## The build's records

| File | One row per | Columns |
|---|---|---|
| `runs/inputs.sha256` | dataset file read | its SHA-256 and its path under `DEN_HOME`, with `labels.zip` |
| `runs/bands.csv` | kept item and band, then items not read | the item, its day and platform, `status` and `reason`; the band, its pixel size, source path, `band_index` (its position in the 10 m or 20 m file, from 1) and its window's path in the store; read offsets (`col_off`, `row_off`), `width`, `height`, `transform` and `crs`; the window's and the file's SHA-256; its offset and quantification value; its metadata file's source, path and SHA-256, with the product, baseline and special values; or the `error` |
| `runs/fetch_audit.json` | — | the fetch's counts by place, its failures, its GDAL options and software, its time, and the SHA-256 of its code, of `items.csv` and of `bands.csv` |
| `runs/frames.sha256` | frame of the store | its SHA-256 and path; the store itself isn't published |
| `runs/coverage.csv` | test quarter and class, with `ignored` for labeled pixels of no scored class | `pixels`; `window_30`, `window_60`, `window_90`, `window_none`; `by_views`, the pixels by number of views, as JSON |
| `runs/classification_by_class.csv` | place and label class | `class_0` to `class_11`: the classification layer's pixel-views by its class over each frame's 90-day window |
| `runs/boundary.csv` | test quarter | `boundary_<class>`, `interior_<class>`, `share`, `half`, `rank`, and `ignored_near`, the labeled pixels whose 7 × 7 square holds an ignored pixel |
| `runs/offsets.csv` | frame covered at every pixel, then place (`summary` is `place`) | `east_m`, `north_m` and `peak` per frame, and `undefined`, why a frame's displacement couldn't be computed (a tied integer peak), empty on every row; per place, `frames` and `[median, smallest, largest]` of each displacement, in meters, positive east and north |
| `runs/build_audit.json` | — | the checks' results; per frame, the acquisitions in each window and the items used; the second implementations' comparisons; the range counts and the DN-0 views left out; the edge columns and rows; and the SHA-256 of the code and every record |

## The count: `artifacts/availability/`

| File | What it holds |
|---|---|
| `items.csv` | every Level-2A item CDSE's catalogue listed over each place, kept or not and why, with each kept item's window, transform and classification layer's SHA-256 |
| `windows.csv` | per place, map date, window (30, 60 or 90 days) and quarter: `acquisitions`, `n_pixels`, `n_clear_strict` and `n_clear_broad` (pixels with at least one clear view, strict: classes 4, 5 and 6; broad: also 2, 7 and 11) and their shares |
| `count_audit.json`, `fetch_audit.json`, `counts.sha256` | the count's and its fetch's audits, and the SHA-256 of the per-pixel counts, which stay in the store |

## Files that aren't tables

`figures/figures.json` records the files the figures read and wrote, with their SHA-256, and the values they print.
