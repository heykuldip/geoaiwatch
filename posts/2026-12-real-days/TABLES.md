# The tables in `runs/`

What each file holds, for reusing the results without reading the code. [`METHOD.md`](METHOD.md) defines the terms (fully actual, block, covered, composite, mask, label-date status) and how contrasts are averaged; `scripts/real_days_analysis.py` writes `cell_level.csv`, `fold_level.csv`, `analysis.txt`, `expectations.json` and `audit.json`, and `scripts/real_days_build.py` the build's four files.

## Throughout

- **Places:** `cube` is DynamicEarthNet's cube, `place` its name: `6466_3380_13` Renshou, `6730_3430_13` Fengcheng, `6813_3313_13` Yangzhou, `7026_3201_13` Andong.
- **Dates:** `date` is a label date, the first day of a month, which the post calls a map date; 84 of them, 21 a place, 2018-04-01 to 2019-12-01.
- **Quarters and folds:** `quarter` is one of an image's four 512 × 512 parts, `NW`, `NE`, `SW` or `SE`, of 262,144 pixels each. `fold` names the quarter held out, so a fold's test quarters are its 84 frames' quarters of that name.
- **Models:** `arm` is `baseline`, `h30`, `h60` or `h90`, the post's four models. A contrast is written `h90 - baseline`, the first model's score minus the second's.
- **Epochs:** 20, 40, 80 and 120; 120 is the primary.
- **Classes:** `agriculture`, `forest_veg`, `impervious`, `soil`, `water`, in that order wherever they're listed.
- **Values:** scores and differences as written by Python's `repr`, unrounded; the post and `METHOD.md` round them.

## `cell_level.csv`

One row per fold, seed, test quarter, model and epoch: 4 folds × 3 seeds × 84 quarters × 4 models × 4 epochs, 16,128 rows. A row is identified by `fold`, `seed`, `cube`, `date`, `quarter`, `arm` and `epoch`; `fold` equals `quarter` in every row. A quarter's own columns (`place`, `status`, its coverage and its label counts) repeat in each of its 48 rows, 3 seeds × 4 models × 4 epochs, so to count over quarters take one row each: `arm` `baseline`, `seed` 0 and `epoch` 120, for example.

- `status`: the quarter's label-date status, `fully_actual`, `entirely_filled` or `other`.
- `covered_all`: `true` if every pixel of the quarter is covered in each of the three blocks, each pixel with at least one fully-actual day in each block, not necessarily the same days (269 quarters); `covered_1_30`, `covered_31_60`, `covered_61_90`: the quarter's pixels covered in each block, of 262,144.
- `n_labelled`: the quarter's pixels with one of the five classes; `n_<class>`: its pixels of each class. Other pixels are ignored.
- `miou`, `iou_<class>`: the model's scores on the quarter, from its confusion matrix.
- `rate_agriculture_to_forest_veg`, `rate_forest_veg_to_agriculture`: true pixels of the first class predicted as the second, over true pixels of the first class.
- `confusion`: the 5 × 5 confusion matrix as JSON, rows the true class and columns the predicted one, classes in the order above; each row sums to that class's `n_<class>`.

## `fold_level.csv`

One row per fold value, or per pooled status value. The fold rows are the four values behind each of `analysis.txt`'s fold summaries, which take their mean, each fold weighted equally in either set, their smallest, largest, standard deviation (divisor n − 1) and the number positive; the summaries themselves aren't rows. The primary, for example, is the mean of the four rows with `aggregation` `quarter`, `set` `all`, `epoch` 120, `contrast` `h90 - baseline` and `measure` `miou`: 0.02127, +0.021 in the post. The status rows are separate, descriptive results at epoch 120, pooled across folds, not further folds; the status counts by place and by fold are in `analysis.txt` only.

- `aggregation`: `quarter`, a contrast taken within each test quarter, averaged over the three seeds, then over the fold's quarters with equal weight; `pooled`, the sensitivity in which each seed's confusion matrices are summed over the fold's quarters before scoring, then the contrast averaged over seeds; `status:<status>`, the descriptive comparison, quarters of that status weighted equally and pooled across folds (`fold` is `pooled`).
- `set`: `all`, the 336 test quarters, or `covered_all`, the 269 covered in all three blocks.
- `epoch`, `contrast`, `measure`: `miou`, `iou:<class>` or `rate:<from>_to_<to>`. With `aggregation` `quarter`, a `contrast` that names one model (`baseline`, say) gives that model's confusion rate itself, not a difference.
- `fold`: `NW`, `NE`, `SW` or `SE`, or `pooled` for the status rows; `n_quarters`: the test quarters behind the value; `value`: a difference in score on its 0-to-1 scale, or, for a contrast naming one model, a rate from 0 to 1.

## `coverage_by_class.csv`

One row per block and class: `n_true`, the class's labeled pixels in the 84 frames; `n_not_covered`, those with no fully-actual day in the block; `share_not_covered`, the second over the first, a fraction from 0 to 1.

## `analysis.txt`

The report as the analysis printed it: the primary, every contrast at epoch 120, the confusion rates, the sensitivities, the comparison by label-date status with its counts by fold and place, and the expectations with their unrounded values. An asterisk marks an IoU or mIoU contrast whose mean has an absolute value of at least 0.020 before rounding.

## `expectations.json`

`expectations`: one entry each for EX1 to EX4, with the plan's statement, the values judged, unrounded, what was judged, whether it was met, and in how many of the four folds it holds.

## `seed_spread.json`

The spread across seeds within each fold, computed after the results (`METHOD.md`). `rows`: one per mIoU contrast and fold at epoch 120, with `seeds`, each seed's mean over the fold's 84 quarters; `mean`, theirs; `fold_level`, the same fold's value in `fold_level.csv`; and `sd`, divisor n − 1. `largest_difference_from_fold_level` is the largest gap between `mean` and `fold_level`; `code` and `inputs` give the commit and the SHA-256 of the files read.

## The runs: `<fold>_s<seed>.json`

One record per fold and seed, 12 in all: the settings; the frames; the GPU, its peak memory and the software versions; the SHA-256 of the build's records and of the four models' common starting state (`start_sha256`); the normalization statistics; the checks passed; each epoch's training loss per model and its seconds (`history`); the scores and confusion matrices of every test quarter at each evaluation epoch (`evaluations`); the SHA-256 of the four models' weights at epoch 120 (`weights`, not published); the seconds; and the operation recorded as non-deterministic.

## Files that aren't tables

- `inputs.sha256`: the 5,684 dataset files the build read, with their SHA-256, paths relative to `DEN_HOME`.
- `composites.sha256`: the store's 84 files, one per frame, with their SHA-256; the store itself isn't published.
- `composite_audit.json`: the build's record: per frame and block, the dates read, the latest date with a fully-actual pixel, the coverage checks and the counts of values outside the valid range; the checks R1 to R7; the code and the software.
- `audit.json`: the analysis's record: checks R10 to R12, the commits of the build, the runs and the analysis, the SHA-256 of the plan, its amendment, the reference tables and every run record, and the GPU model.
