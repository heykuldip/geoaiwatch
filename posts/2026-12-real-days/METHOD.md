# Method: what a history of real days adds to a land-cover model, at four places

Companion to the GeoAI Watch post "Back in the days". It covers the data, the inputs and the models, how they were trained and compared, what was fixed in advance and in what order, the expectations and how each fared, the limits, and where each number in the post comes from. The post says "map date" for what this file and the code call a label date: the first day of a month, the day each of DynamicEarthNet's labels describes.

## Data

[DynamicEarthNet](https://arxiv.org/abs/2203.12560) (Toker et al., 2022) gives each of its places a Planet Fusion surface-reflectance image (PF-SR) and a quality file (PF-QA) for every day of 2018 and 2019, and a land-cover label for the first day of each month. The quality files come with the dataset's original archive at [TUM](https://mediatum.ub.tum.de/1650201), not with its compressed video release. This analysis uses the four places of the [near-infrared post](../2026-11-near-infrared): Renshou (`6466`), Fengcheng (`6730`), Yangzhou (`6813`) and Andong (`7026`), each image 1,024 × 1,024 pixels at 3 m pixel spacing and split into that post's four 512 × 512 quarters, NW, NE, SW and SE.

The frames are the label dates whose 90 days before lie wholly in the series: 21 a place, 2018-04-01 to 2019-12-01, 84 in all. Each place's label dates and the 90 days before each make 700 days read, 2018-01-01 to 2019-12-01. The labels keep the near-infrared post's five classes, agriculture, forest_veg, impervious, soil and water (its `artifacts/screen_result.json`); other label pixels are ignored in training and scoring. PF-SR's four bands, blue, green, red and NIR on disk, are used as red, green, blue and NIR reflectance, divided by 10,000, as the archive gives them. Values outside the [specification's](https://web.archive.org/web/20220111190640/https://assets.planet.com/docs/Planet_fusion_specification_March_2021.pdf) valid range, 1 to 10,000 (Table 3), were to be counted and recorded, not clipped: there were none, in the 84 label-date images or in the fully-actual days that enter the composites (`runs/composite_audit.json`). The build reads every file once and stops if a day's file is missing, duplicated or unreadable; `runs/inputs.sha256` lists the 5,684 files it read, the 5,600 PF-SR and PF-QA files and the 84 label rasters, with their SHA-256.

## The inputs

L1, L2 and L3 are PF-QA's layers 1 to 3 of one pixel on one day, a pixel-day, tested on their integer codes, as in the [gap-filling post](../2026-11-gap-filling/METHOD.md).

| Term | Test |
|---|---|
| nodata | L1, L2 or L3 is −1000 |
| fully actual | not nodata, and L1 = 1: in the specification's words, "no gap-filling (i.e., real PS/S2/L8 data)" (Table 5; §3.2) |
| block [a, b] | the days from b to a days before the label date: [1, 30], [31, 60] and [61, 90] |
| covered | a pixel with at least one fully-actual day in the block |
| composite | for one block, per pixel and band, the median of PF-SR over the pixel's fully-actual days in the block, the mean of the middle two for an even number; pixel by pixel, with no spatial operation |
| mask | 1 where the pixel is covered in the block, 0 where it isn't |
| label-date status | of a test quarter on its label date: fully actual where L1 = 1 in every pixel, entirely filled where L1 = 100 in every pixel, other otherwise (the post's "the rest") |

One network takes 19 channels: the label date's red, green, blue and NIR, then, for blocks [1, 30], [31, 60] and [61, 90] in turn, the composite's four bands and the block's mask. The post calls each of the four sets of inputs a model:

| Model | Blocks | Channels |
|---|---|---|
| Baseline | none | 4 |
| H30 | [1, 30] | 9 |
| H60 | [1, 30], [31, 60] | 14 |
| H90 | [1, 30], [31, 60], [61, 90] | 19 |

A model's unused channels are 0 in every pixel after normalization, so each model's input is H90's with the channels after its own set to 0. Where a pixel isn't covered in a block, the composite's bands are 0 after normalization and its mask 0: masked, not filled. Every model takes the label date's PF-SR as the benchmark gives it, gap-filled pixels included. The label date is the date a label describes, not a cutoff for the information in the inputs: fully actual means not gap-filled by the test above, not raw, and only the history is limited to days before the label date, which reduces look-ahead without removing it (*Limits*). Of the labeled pixels of the 84 frames, 3% have no fully-actual day in block [1, 30], 2% in [31, 60] and 1% in [61, 90]; by class, from 1% to 3% in the first block (`runs/coverage_by_class.csv`).

## The models and their training

The network is the near-infrared post's U-Net with an ImageNet ResNet-34 encoder and five output classes. It is built with four input channels, as that post built it, and its first convolution then widened to 19 channels, whose 15 history filters start at 0. For each fold and seed, the four models are independent copies of one initial state, each with its own parameters, buffers and AdamW optimizer; an unused channel's filters get no gradient and stay at 0. Normalization is per channel, from the fold's training pixels only: the label date's bands over all of them, each composite band over the training pixels covered in its block; masks aren't normalized, and the four models share the statistics.

Training follows the near-infrared post's settings, apart from the frames and the draws. Each quarter is held out once; the three training quarters are recessed 32 pixels from the shared central edges, as three 480-pixel squares, and each 256-pixel training crop lies wholly inside one of them. Eight crops a frame and batches of 16 make 42 batches an epoch, for 120 epochs, with AdamW at a learning rate of 1e-4 and weight decay of 1e-4, and cross-entropy over the training region's labeled pixels. Augmentation is flips and rotations by multiples of 90 degrees, the same for every channel and model. Each epoch draws its crops, flips and rotations afresh, from a generator seeded by the seed, the epoch and the item, where the near-infrared post drew them once per seed. The four models train in one run from the same batches, each taking one optimizer step per batch.

Seeds 0, 1 and 2 over four folds make 12 runs, all on one GPU model. The held-out quarter is scored at epochs 20, 40, 80 and 120, with the whole frame as input, in evaluation mode, with nothing fitted to it; epoch 120 is the primary. There is no validation split and no early stopping. Each run saves the four models' weights at epoch 120; they aren't published, and each run's record gives their SHA-256. Deterministic algorithms were requested, but the 2-D cross-entropy's forward pass on the GPU has no deterministic version, so a rerun isn't guaranteed to reproduce the committed weights or scores exactly.

## What was compared

The unit is a test quarter: one place, label date and held-out quarter, 336 in all, 84 in each fold, each holding at least 1,024 pixels of every class. Per quarter and model, the mIoU over the five classes and each class's IoU come from the quarter's confusion matrix. A contrast A − B is taken within each test quarter and averaged over the three seeds; quarters weigh equally within a fold; the four fold values are reported with their mean, smallest, largest, standard deviation (divisor n − 1) and how many are positive. The headline value is the mean of the four fold values.

- **Primary:** H90 − Baseline, ΔmIoU at epoch 120 over all 336 test quarters.
- **Secondary:** H30 − Baseline and H60 − Baseline; the increments, H30 − Baseline the first, H60 − H30 the second and H90 − H60 the third, which sum to H90 − Baseline; each class's ΔIoU for every contrast; the agriculture-to-forest_veg and forest_veg-to-agriculture confusion rates (the true pixels of the first class predicted as the second, over the true pixels of the first class), averaged as the scores are; and each contrast by label-date status, quarters weighted equally within each status and pooled across folds, which is descriptive (*Limits*).
- **Sensitivities:** the confusion matrices pooled over each fold's test quarters before scoring; epochs 20, 40 and 80; and the 269 test quarters covered in all three blocks, the same set for every model.

The plan sets the threshold at 0.020 and describes it as "The smallest per-class IoU difference of practical interest, from the near-infrared post; here also applied to ΔmIoU." It marks practical interest, not statistical significance; no test was planned, and the four folds share most of their training pixels.

## What was fixed in advance, and in what order

The commits below are in the private repository where the work was developed, which isn't published because it also holds working notes and paths specific to the computing cluster; this repository holds a cleaned copy of the code and results. Their order is my record and can't be checked from here. What can be checked here is the files: `runs/audit.json`, `runs/composite_audit.json`, each run's record and `figures/figures.json` give the SHA-256 of every file they used.

| Commit | What |
|---|---|
| `a9c9761` | The plan frozen: the frames, inputs, models, training, estimands, threshold, expectations, checks and limits, before any composite was built or any model with history inputs trained |
| `6740a05` | Amendment 1, before any composite or result: eight clarifications of how the code reads the plan, changing no definition, estimand, expectation or check |
| `9de2142` to `3de5e7e` | The code: the build, the training run, the analysis and their tests, changed up to `3de5e7e` before the run that counts; a job script that names the cluster's settings stays private |
| `3b9a55e` | The composites' records, `runs/inputs.sha256`, `composites.sha256`, `composite_audit.json` and `coverage_by_class.csv`. No value fell outside the valid range, so the plan needed no change |
| `0728a7a` | The 12 runs' records, `runs/<fold>_s<seed>.json` |
| `d9ba70b` | The analysis: `runs/analysis.txt`, `cell_level.csv`, `fold_level.csv`, `expectations.json` and `audit.json` |
| `88b0cf7`, `c4aca9d` | The spread across seeds within each fold, its code and its record `runs/seed_spread.json`, decided on and computed after the results had been seen |
| `8d66b4e` | The figures' code, written after the results |
| `1461cb1` | The figures, figure 1 on Renshou 2019-12-01 by the rule *Figure 1's frame* gives, fixed before any composite was viewed |
| `f48b898`, `b28e0b6` | Figure 1 on a frame chosen by a second rule, "model" for each set of inputs, figure 2's legend shortened, and the figures redrawn |
| `22bf508`, `45ec687` | Figure 1 by the first rule again, the other changes kept, and the figures redrawn; figures 2 to 4 byte for byte as at `b28e0b6` |

## The expectations, and how each fared

I wrote four expectations before any composite was built or any model with history inputs trained, with every result of the near-infrared and gap-filling posts in view (*Already seen*), so they're expectations informed by those results, not blind predictions. Each was judged at epoch 120 over all 336 test quarters, on the mean of the four fold values before rounding; "positive" and "larger" are strict, "at least" includes the bound, and none is a test of significance (`runs/expectations.json`).

| | Expectation, as the plan words it | Observed | |
|---|---|---|---|
| EX1 | "Adding history improves on the baseline: the ΔmIoU over the baseline is positive for each of H30, H60 and H90." | +0.006, +0.015 and +0.021, each positive in all four folds | met |
| EX2 | "H90's ΔmIoU over the baseline is at least +0.020." | +0.021; at least +0.020 in three of four folds, not NW's (+0.011) | met |
| EX3 | "The increments diminish as older blocks are added: the first increment is larger than the second, and the second is larger than the third." | +0.006, +0.009 and +0.006: the first isn't larger than the second; the full order holds in no fold | not met |
| EX4 | "Agriculture and forest_veg each gain at least +0.020 IoU from H90 over the baseline." | agriculture +0.038, forest_veg +0.019; both in two of four folds | not met |

## Already seen

Before the plan was frozen, as it lists them: every result of the near-infrared post, its held-out gains by test quarter, class, fold, evaluation epoch and label-date status; every result of the gap-filling post, including each quarter's coverage in each window and block and each quarter's label-date status; and the counts the plan takes from that post's tables, 84 frames, 336 test quarters, 269 covered in all three blocks, and 60, 211 and 65 quarters fully actual, entirely filled and other. Not seen: any composite, any model with history inputs, or any result of the four models.

## More numbers

The post keeps to a few numbers. These are more, from the same files; folds are in the order NW, NE, SW, SE. `runs/analysis.txt` reports every estimand, sensitivity and expectation the plan sets: each contrast's mIoU and per-class IoU by fold at epoch 120, over all quarters, over the covered quarters and pooled; mIoU at epochs 20, 40 and 80; each model's two confusion rates and their differences between models; and every contrast by label-date status, the increments included. `runs/fold_level.csv` holds the same fold values at full precision (`TABLES.md`), and `runs/coverage_by_class.csv` each class's uncovered pixels in each block, with their counts.

- **The primary,** H90 − Baseline at epoch 120: +0.011, +0.028, +0.022 and +0.024; standard deviation 0.007 (`fold_level.csv`).
- **Sensitivities** of the primary, each positive in all four folds: epoch 20, +0.016; epoch 40, +0.018; epoch 80, +0.024 (standard deviation 0.001); the 269 quarters covered in all three blocks, 69, 72, 57 and 71 by fold, +0.022 (+0.014 to +0.030); pooled confusion, +0.018 (+0.009, +0.018, +0.022, +0.023).
- **The other contrasts** at epoch 120: H30 − Baseline +0.006 (+0.005 to +0.009), H60 − Baseline +0.015 (+0.002 to +0.020), each positive in all four folds. The increments by fold: first +0.009, +0.005, +0.005, +0.006; second +0.010, +0.014, +0.015, −0.004; third −0.008, +0.010, +0.002, +0.021. The three increments, first, second and third: at epoch 20, +0.002, +0.004, +0.010; at epoch 40, +0.003, +0.007, +0.009; at epoch 80, +0.005, +0.005, +0.014; in the 269 covered quarters, +0.007, +0.009, +0.006; pooled, +0.004, +0.010, +0.004. They sum to H90 − Baseline within 1.1e-16.
- **By class,** H90 − Baseline at epoch 120, each positive in all four folds: agriculture +0.038 (+0.004 to +0.065; standard deviation 0.027), forest_veg +0.019 (+0.009 to +0.029), impervious +0.009 (+0.002 to +0.016), soil +0.014 (+0.009 to +0.021), water +0.026 (+0.022 to +0.031). Pooled: agriculture +0.017 (−0.035, +0.029, +0.041, +0.034), forest_veg +0.015, impervious +0.010, soil +0.010, water +0.038. In the 269 covered quarters: +0.038, +0.019, +0.010, +0.015 and +0.029.
- **Confusion rates** at epoch 120. Agriculture predicted as forest_veg: Baseline 32% (23% to 42% by fold), H30 31%, H60 30%, H90 30%; H90 − Baseline −0.019, lower in all four folds. Forest_veg predicted as agriculture: Baseline 12% (7% to 15%), H30 12%, H60 12%, H90 11%; H90 − Baseline −0.011, lower in all four folds. Each rate is a test quarter's, averaged as the scores are.
- **By label-date status,** pooled across folds: H90 − Baseline +0.021 fully actual, +0.021 entirely filled, +0.023 other; H60 − Baseline +0.013, +0.015, +0.018; H30 − Baseline +0.005, +0.005, +0.010. The quarters, by place (Renshou, Fengcheng, Yangzhou, Andong): fully actual 8, 19, 13 and 20; entirely filled 64, 55, 58 and 34; other 12, 10, 13 and 30. By fold: 13, 17, 15 and 15; 53, 53, 51 and 54; 18, 14, 18 and 15.
- **The spread across seeds** within each fold, decided on and computed after the results had been seen: for H90 − Baseline at epoch 120, each seed's mean over the fold's 84 quarters, seeds 0, 1 and 2, and their standard deviation: NW +0.022, −0.010, +0.022 (0.018); NE +0.011, +0.046, +0.027 (0.018); SW +0.023, +0.021, +0.022 (0.001); SE +0.028, +0.021, +0.022 (0.004). Fold-and-seed values positive, of 12: H30 − Baseline 11, H60 − Baseline 11, H90 − Baseline 11, H60 − H30 10, H90 − H60 8, the last negative in all three NW seeds (`runs/seed_spread.json`). It changes no estimand, sensitivity, threshold or verdict.

## Figure 1's frame

Figure 1 shows one frame's inputs: the label-date image and the three composites, each block's uncovered pixels in gray, with one stretch for all four panels, from the label-date image's red, green and blue, each band between its 1st and 99th percentiles with gamma 0.75, as the near-infrared post drew its frame. The rule, fixed before any composite was viewed, from the gap-filling post's `runs/windows.csv`: of the 84 frames, the one with the most pixels that have no fully-actual day in block [1, 30], the earliest date and then the first place on a tie. It picks Renshou 2019-12-01, with 793,099 of its 1,048,576 pixels uncovered in that block and none in the other two, and all four quarters entirely filled at the label date; the next is Fengcheng 2019-03-01, with 591,384, so there was no tie. After the first render, a second rule was tried, the frame with the most uncovered pixels in its least-affected block, which picks Renshou 2018-08-01, the only frame with uncovered pixels in all three blocks; the figures were redrawn with it. Comparing the two pictures, I went back to the first rule, which shows a block with gaps beside covered ones more clearly. So figure 1 was chosen between two rendered candidates by eye. It illustrates the inputs; no estimand depends on it.

## Limits

- **Only the history is reduced-look-ahead.** The composites use only fully-actual pixel-days before the label date, but fully-actual pixels may carry information from later observations through Fusion's processing: calibration against Sentinel-2 and Landsat 8 references sampled from a window typically a year wide (§4.3), alignment to clear images around the date, which can be later ones (§4.5), smoothing with the days either side (§4.4), and processing in backfill (§4.7). The quality layers don't show how much. The inputs aren't called causal.
- **The label-date image's fill draws on other days.** Every model takes the label-date image as the benchmark gives it; where it's filled, typically up to six images from before and after the date, when available, feed the fill (§4.4), and some may be the same real days the composites hold. The contrasts measure what the composites add beyond that image, not the value of history over a single real observation. On their label dates, 211 of the 336 test quarters are entirely filled.
- **Fully actual includes Sentinel-2 and Landsat 8 data of the day,** used where PlanetScope data were missing or masked (Table 5; §3.2).
- **Reflectance and masks together.** The composites' reflectance can't be separated from their masks under this design. In the 269 quarters covered in all three blocks, every mask is 1 across the scored quarter, but the masks still vary beyond it, within the network's view, and constant masks differ from the baseline's zeros and were trained with varying masks elsewhere; that set's places also differ from the full set's (50, 60, 79 and 80 quarters at Renshou, Fengcheng, Yangzhou and Andong). It isn't a mask ablation.
- **Length and number together.** History length and the number of composites rise together, so the models measure the incremental value of progressively older monthly composites, not the separate effect of history duration or of how often the satellites observe.
- **Not the near-infrared post's baseline.** The baseline trains on 84 frames, not 96, with crops drawn afresh each epoch, so its scores aren't compared with that post's.
- **Status describes.** The label-date status varies with place, date and season, so the comparison by status describes; it doesn't estimate an effect of gap filling.
- **A spatial holdout, not of places or dates.** The test quarters are held-out quarters of the same frames, in Fusion products as supplied. The crop and normalization rules keep this pipeline from reading held-out coordinates into training; they don't undo Fusion's own spatial processing, whose gap filling and smoothing use neighboring pixels (§4.4), and don't establish spatial independence.
- **Four places,** chosen by the near-infrared post's label-support screen; one network and one task. Not a statement about DynamicEarthNet as a whole.

## The build, the runs and the figures

`scripts/real_days_build.py` read the 5,684 files once and wrote the 84 frames' composites, masks, label-date images and labels to a store outside the repository, about 5.1 GiB on disk (`du -sh`), one uncompressed file a frame whose bytes depend on its arrays alone; `runs/composites.sha256` lists them. It passed checks R1 to R7, among them that each quarter's covered pixels per block equal the gap-filling post's `windows.csv` and its blocks covered equal `block_coverage.csv`, and that each composite equals an independent computation on sampled pixels. It took 2 h 11 min as one job, with Python 3.11.16, numpy 1.26.4 and rasterio 1.4.4 with GDAL 3.12.3.

`scripts/real_days_train.py` ran each fold and seed: 5,040 steps of each of the four models, checks R8 to R10 as it went, on an NVIDIA A100-SXM4-80GB, 1,277 to 1,396 seconds a run and 4.36 GPU-hours for the 12, with at most 3.39 GiB of GPU memory. The 12 were submitted to two GPU models, the first to start fixing the model for all of them; the other model's tasks were cancelled before any training. Each run's record names its GPU, its software versions and one non-deterministic operation. `scripts/real_days_analysis.py` read the 12 records once, passed checks R10 to R12, and wrote the analysis's five files; its `audit.json` names the commits of the build, the runs and the analysis, and the SHA-256 of the plan, its amendment and every record. `scripts/real_days_seed_spread.py`, written after the results, computed the seed spread from the committed `cell_level.csv`, checking each fold's mean of its three seeds against `fold_level.csv`. `scripts/real_days_figures.py` drew the figures on one CPU, recomputing every value it draws from a second file and stopping if any differ; `figures/figures.json` records the files it read and wrote, with their SHA-256.

## Where the numbers come from

| Number or statement in the post | Where |
|---|---|
| 211 of 336 test tiles entirely filled; 60 fully actual, 65 the rest | `runs/cell_level.csv`, `status`; `analysis.txt`, descriptive |
| 3% and 1% of labeled pixels with no fully-actual day | `runs/coverage_by_class.csv`, summed over classes in each block |
| 84 images, 21 a place; 12 runs | `runs/audit.json`; the 12 `runs/<fold>_s<seed>.json` |
| Figure 1: Renshou 2019-12-01, 24% covered in the most recent month, all in the two before, entirely filled | `figures/figures.json`, `frame` and `printed`; the gap-filling post's `runs/windows.csv` and `label_cells.csv` |
| +0.006, +0.015, +0.021; +0.011 to +0.028; positive in all four folds | `runs/fold_level.csv`; `analysis.txt` |
| +0.020 crossed in three of four folds | `runs/expectations.json`, EX2 |
| +0.022 in 269 quarters; +0.018 pooled | `runs/analysis.txt`, sensitivities |
| A standard deviation of 0.018; −0.010; 11 of 12 | `runs/seed_spread.json` |
| +0.006, +0.009, +0.006; no fold in the expected order; the oldest month negative in all three NW seeds | `runs/analysis.txt`; `expectations.json`, EX3; `seed_spread.json` |
| Pooled: +0.038, +0.017, +0.015, +0.010, +0.010, positive in every fold but agriculture's NW (−0.035); by the tile average: +0.038, +0.026, +0.019, +0.014, +0.009 | `runs/analysis.txt`; `fold_level.csv` |
| 32% to 30%; 12% to 11% | `runs/analysis.txt`, confusion rates |
| +0.016, +0.018, +0.024; +0.010, +0.009, +0.014; +0.002 to +0.005 | `runs/analysis.txt`, sensitivities by epoch |
| +0.021, +0.021, +0.023; 60, 211, 65; 64 and 34 of 84 | `runs/analysis.txt`, descriptive |
| What the specification says | [*Planet Fusion Monitoring Technical Specification*](https://web.archive.org/web/20220111190640/https://assets.planet.com/docs/Planet_fusion_specification_March_2021.pdf), version 1.0.0-beta.3, March 2021: Table 3, Table 5, §3.2, §4.3, §4.4, §4.5 and §4.7 |

## Licences

Text: CC BY-NC-ND 4.0. Figures and results tables: CC BY-SA 4.0. Code: MIT. Imagery in the figures: Planet Fusion © 2021 Planet Labs Inc. / DynamicEarthNet (Toker et al. 2022) · CC BY-SA 4.0 · modified.
