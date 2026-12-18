# Method: what extra colors bring to land-cover mapping, at four places

This note goes with the [GeoAI Watch post](https://www.geoaiwatch.com/p/a-colorful-blur) of December 2026 and the code and tables in this folder. The design is described below; the reported results come from the files in `runs/` and `artifacts/availability/` and from the figures' record, `figures/figures.json`, and *Where the numbers come from* says which.

## Data

The four places, map dates and labels are the [near-infrared post](../2026-11-near-infrared)'s: DynamicEarthNet's cubes `6466_3380_13` (Renshou), `6730_3430_13` (Fengcheng), `6813_3313_13` (Yangzhou) and `7026_3201_13` (Andong), with a land-cover map on the first day of each month, the map date, from January 2018 to December 2019: 96 frames, 24 a place. Fusion's image of each map date is the dataset's PF-SR file, four bands at 3 m pixel spacing, gap-filled where the dataset fills it. Five of the dataset's seven classes are scored; wetlands, snow and ice, and labels that aren't a single class (not one-hot) are ignored: neither scored nor counted as another class.

Sentinel-2 is Level-2A, Collection 1 (processing baselines 05.00 and 05.10), from the Copernicus Data Space Ecosystem (CDSE), read over its S3 endpoint. The count of clear views listed CDSE's items over each place from 2017-10-03 to 2019-11-30 and kept one item per platform and UTC day, among the tiles in the place's own UTM zone: 146, 296, 296 and 147 acquisitions.

## The inputs

**Fusion at 3 m (F3)** is the map-date image, reflectance as stored divided by 10,000. **Fusion averaged (F10)** is each band's mean over the Fusion pixels whose centers fall in each 10 m pixel of Sentinel-2's grid, put back on the 3 m grid, so it uses the same four bands, with Fusion's processing and gap filling, averaged onto Sentinel-2's grid; since 10 m isn't a multiple of 3 m, the number of Fusion pixel centers in a 10 m pixel varies.

**The composite.** For each Fusion pixel, its Sentinel-2 views are the kept acquisitions whose classification layer (`SCL`, at 20 m) gives the 20 m pixel containing its center as vegetation, not vegetated or water (classes 4, 5 and 6): strict clear. Its window is the 30 days ending the day before the map date if any view falls there, else 60, else 90; with none in 90 days, the pixel is uncovered, its composite 0 and its mask 0, never filled. Each of ten bands, B02, B03, B04 and B08 at 10 m and B05, B06, B07, B8A, B11 and B12 at 20 m, is the median of the window's views, each view's reflectance from its own product's offset and quantification value, at the band's own pixel containing the Fusion pixel's center (containing-cell assignment, computed exactly in whole millimeters, a center on an edge taking the pixel east and south of it). Nothing is resampled, smoothed, sharpened or shifted. A view with DN 0 in a band is left out of that band's median at that pixel (amendment 2, below). Reflectance below 0 or above 1 is kept, not clipped. The windows, the counts of views and the mask come from the classification layer, so a pixel counted as covered can lack a valid view in a band where amendment 2 left one out (*Amendment 2*, below).

**S4** is the composite's B04, B03, B02 and B8A, the four bands matching Fusion's, with the mask, which marks where the classification layer found a clear view within 90 days; **S10** adds B05, B06, B07, B08, B11 and B12. Of the 384 test quarters' 100,368,704 labeled pixels, 93,085,674 (93%) have a view classified as clear within the 30 days, 6,729,471 (7%) first within 60 and 488,712 (0.5%) first within 90, and 64,847 are uncovered.

## The models and their training

One network for all six: the near-infrared post's U-Net with a ResNet-34 encoder from ImageNet weights, its first convolution widened from 4 to 15 input channels, the new filters starting at 0. The channels are Fusion's red, green, blue and near-infrared (at 3 m or averaged); the composite's B04, B03, B02, B8A and its mask; then B05, B06, B07, B08, B11 and B12. F3 and F10 use the first 4 channels, the S4 models the first 9, the S10 models all 15; channels after a model's active ones are 0. Normalization statistics come from each fold's training pixels, per pixel size.

Each run trains the six models from one start, each with its own AdamW optimizer (learning rate 1e-4, weight decay 1e-4), on the same batches: 120 epochs of 48 batches of 16 crops of 256 × 256 pixels, eight crops a frame, drawn afresh each epoch with flips and rotations, from the fold's three training quarters, recessed 32 pixels from the held-out quarter. The held-out quarter is scored at epochs 20, 40, 80 and 120 with the whole frame as input; epoch 120 is primary. Four folds, each holding out one quarter of every frame, and seeds 0, 1 and 2: 12 runs, all on an NVIDIA A100 80 GB.

## What was compared

The unit is a test quarter: 384 in all, 96 a fold. Per quarter and model, the strict mIoU over the five classes (agriculture, forest_veg, impervious, soil, water) and each class's IoU come from its confusion matrix. A contrast is a sum of models' scores with signs, taken within each test quarter and seed, averaged over the three seeds; a fold's value is the mean over its 96 quarters; the headline is the mean of the four fold values.

- **Primary:** (F10+S10) − (F3+S4), ΔmIoU at epoch 120. It equals *colors at 10 m* less *pixels with S4*. Where pixels with S4 is positive, a positive primary is read as the six bands' gain at 10 m exceeding the detail 3 m adds beside the four bands; the three are reported together.
- **Pixels:** F3 − F10, (F3+S4) − (F10+S4) and (F3+S10) − (F10+S10).
- **Colors:** (F3+S10) − (F3+S4) and (F10+S10) − (F10+S4); **colors by pixel size**, the first less the second.
- **The composite's four:** (F3+S4) − F3 and (F10+S4) − F10; **the four bands by pixel size**, the second less the first.
- **Per class:** each contrast's ΔIoU.
- **Boundary and interior:** a boundary pixel is a labeled pixel of a scored class with a pixel of another scored class in the 7 × 7 square around it in the map date's label; ignored pixels count as neither. The regional gain is a contrast's gain in the share of boundary pixels predicted correctly less its gain on interior pixels, within each quarter.
- **Heterogeneity halves:** each fold's 96 quarters split 48 and 48 by their share of boundary pixels, and a contrast's ΔmIoU in the more heterogeneous half less the other.
- **Sensitivities:** epochs 20, 40 and 80; pooled confusion, each fold's test pixels summed before scoring; and the 156 test quarters whose every pixel has a view classified as clear within the 30 days (35, 40, 33 and 48 by fold).

The 0.020 threshold, the near-infrared post's smallest per-class IoU difference of practical interest, applies to ΔmIoU too. It marks practical interest, not significance: no test was planned, and the four folds share most of their training pixels.

## What was fixed in advance, and in what order

The plan isn't published. Its lines below are quoted from it, and these private commits, in order, record each step:

| Commit | What it holds |
|---|---|
| `473c148` | the count of clear views, from the classification layers alone, before any design choice |
| `992135d` | the count rerun under the exact center rule, before the plan |
| `5596bfe` | the plan, version 1, with the author's expectations, written before any Sentinel-2 reflectance value was examined (two B02 windows had been read on 5 Dec to time the reads, their values not printed) and before any model with these inputs trained |
| `e532ab7` | version 2, after the first round of an external review of the plan |
| `146ea91` | version 3, frozen after the second round |
| `8ac2828` | amendment 1, the code's readings of the plan as clarifications, with the fetch's code, before the fetch that counts read any band window |
| `c194635` | the code's SHA-256 recorded after an external review of the code against the plan (code at `74370c7`) |
| `d550fce` | the fetch's records, with the code recorded at `c194635`; read again at `d37c0b6` |
| `fbd32c5` | the code's SHA-256 recorded again (code at `e4c9b96`), after the first build stopped at check R6 with nothing written: the check module read stored transforms as exact, so it found no pixel center on an edge where the rule has them; the fix reads them to the millimeter, as the rule says, and changes no value the build computes |
| `d37c0b6` | the fetch's records, every band window read again from CDSE with the code recorded at `fbd32c5` |
| `4f7800f` | amendment 2, after the next build stopped at check R5 with nothing written, before any model trained |
| `4937311` | the code's SHA-256 recorded again (code at `4f7800f`) |
| `7a22842` | the build's records |
| `9a13f84` | the 12 runs' records |
| `ea3b520` | the analysis's outputs |
| `765a8d2` | the figures |

**Amendment 2.** The plan held both "DN 0 is no data" and "a view with a DN outside 1 to 32,767 stops the build". At 2,101 views, isolated pixels of the 10 m bands held DN 0 inside cells the 20 m classification gives as clear. The amendment keeps the first rule: such a view is left out of that band's median at that pixel, its other bands unchanged; a covered pixel with no view left in a band holds 0 there (72 pixels in B02 and 45 in B08, all at Andong). The fix to R6 and amendment 2 came after the code's review had closed; both went to the evidence review of this post.

## The expectations, and how each fared

The author set four expectations on 6 Dec 2026, with every result of the earlier posts and the count in view, before any Sentinel-2 reflectance value was examined (the two B02 windows of *Already seen* had been read for timing, their values not printed) or any model with these inputs trained; the fourth is the second half of the question. Each is judged at epoch 120 over all 384 test quarters on the unrounded mean of the four fold values, its inequalities strict; an expectation is met when every part holds. None is a test of significance.

- **EX1, spatial detail.** *"F3 should outperform F10, demonstrating the value of Planet Fusion's finer spatial information. The improvement should be evident for small objects, heterogeneous landscapes and land-cover boundaries."* Read as (a) F3 − F10 > 0: +0.014, in 4 of 4 folds; (b) the regional gain of F3 over F10 > 0: +0.003, in 2 of 4; (c) F3 − F10 in each fold's more heterogeneous half, less in its other half, > 0: +0.005, in 3 of 4. **Met.** In folds NW and NE, the halves follow the places: every Renshou and Yangzhou quarter is in the more heterogeneous half and every Fengcheng and Andong quarter in the other; and Fengcheng, all in the other half, has the largest F3 − F10 of the four places, +0.0205. So (c) compares places as much as heterogeneity.
- **EX2, multi-sensor benefit.** *"Adding Sentinel-2's four comparable spectral bands should provide greater improvement at 10 m than at 3 m: (F10+S4)-F10 > (F3+S4)-F3."* [(F10+S4) − F10] − [(F3+S4) − F3] = +0.006, in 4 of 4. **Met.** The four bands bring their sensor and their days together, so this can't tell complementary sensing from added time.
- **EX3, spectral gain by class.** *"Adding Sentinel-2's six additional bands should improve classification beyond the four-band configuration. The largest gains are expected for classes whose discrimination depends on vegetation characteristics, surface moisture or material composition, rather than primarily on spatial detail."* Read as (a) colors > 0 at each pixel size: +0.012 at 3 m and +0.013 at 10 m, each in 4 of 4; (b) the six bands' mean ΔIoU over agriculture, forest_veg and soil larger than over impervious and water: +0.009 at 3 m, in 4 of 4, and +0.010 at 10 m, in 3 of 4. **Met.**
- **EX4, spectral gain by pixel size.** The six bands add more at 10 m than at 3 m: colors by pixel size < 0: −0.001, in 2 of 4. **Met,** by a margin too small to read anything into.

No part reaches 0.020. `runs/expectations.json` gives every value unrounded.

## Already seen

Before the plan: every result of the earlier posts, the count of clear views (`artifacts/availability/`), and two classification windows and two B02 windows read to time the reads, none of whose values were printed.

## More numbers

At epoch 120, all 384 test quarters (`runs/analysis.txt`):

| Contrast | ΔmIoU | Folds positive | Fold range |
|---|---|---|---|
| primary, (F10+S10) − (F3+S4) | +0.005 | 4 | +0.001 to +0.009 |
| pixels, F3 − F10 | +0.014 | 4 | +0.009 to +0.019 |
| pixels with S4 | +0.008 | 4 | +0.002 to +0.011 |
| pixels with S10 | +0.007 | 4 | +0.003 to +0.011 |
| colors at 3 m | +0.012 | 4 | +0.004 to +0.019 |
| colors at 10 m | +0.013 | 4 | +0.010 to +0.0197 |
| colors by pixel size | −0.001 | 2 | −0.008 to +0.009 |
| the composite's four at 3 m | +0.011 | 3 | −0.004 to +0.021 |
| the composite's four at 10 m | +0.017 | 4 | +0.014 to +0.022 |
| the four bands by pixel size | +0.006 | 4 | +0.001 to +0.018 |

Each model's mIoU, for scale: F3 0.463, F10 0.449, F3+S4 0.474, F10+S4 0.466, F3+S10 0.485, F10+S10 0.479.

The primary under the sensitivities: −0.001 at epoch 20, +0.004 at 40 and +0.002 at 80, each with one fold negative; pooled, +0.005, positive in 2 of 4 folds; on the 156 quarters covered within 30 days, +0.004, in 4 of 4. Colors at 10 m was +0.013, +0.011 and +0.011 at epochs 20, 40 and 80, and pixels with S4 +0.014, +0.007 and +0.009.

Per class, the largest values: F3 − F10, impervious +0.033 and agriculture +0.018; colors, agriculture +0.025 at 3 m and +0.035 at 10 m; the composite's four, water +0.037 at 3 m and +0.035 at 10 m. The primary: agriculture +0.028, impervious −0.011. On boundary pixels, the primary's share correct changed by −0.002, on interior pixels by +0.010, a regional gain of −0.012. Every contrast's per-class, regional and halves' values are in `runs/analysis.txt`.

Of each place's impervious pixels, 79% to 93% lie in the boundary band (`runs/boundary.csv`).

**The offset.** On the 69 frames covered at every pixel within 90 days, the composite's B04 against the averaged red, on Sentinel-2's 10 m lattice within the frame without its outermost row and column, each array less its mean and multiplied by a two-dimensional Hann window, by phase correlation refined to 0.1 m, gives the composite's apparent global displacement from Fusion, positive east and north. Per place, the median in meters (smallest, largest): Renshou, 21 frames, east −0.8 (−4.2, +0.7), north +1.4 (−1.3, +6.2); Fengcheng, 14, east −1.75 (−4.4, −0.2), north +5.45 (+3.0, +7.0); Yangzhou, 22, east −1.85 (−3.1, −0.5), north +7.25 (+1.4, +9.5); Andong, 12, east −2.85 (−6.7, −1.1), north +3.05 (−0.9, +8.0). Descriptive: nothing was shifted, and change on the ground, radiometry and local distortion can each affect it.

**Range counts.** No PF-SR value lay below 1 or above 10,000. Of the Sentinel-2 views entering composites, reflectance below 0 was most common in B02 at Andong (0.6%) and Yangzhou (0.4%), and above 1 in B08 at Andong (0.1%); every place and band is in the build's audit. They were kept.

## Figure 1's frame

Yangzhou 2018-04-01, its northwest quarter, the near-infrared post's example, chosen before any composite was viewed. 258,487 of its 262,144 pixels (99%) have a view classified as clear within the 30 days, the rest within 60.

## Limits

- **Block means aren't a sensor's optics.** F10 keeps Fusion's processing and gap filling; a 10 m sensor would differ in its point spread, noise and view. The center-based means use varying numbers of Fusion pixels per 10 m pixel and are assigned back to the 3 m grid; mixing at boundaries, noise averaging and the common lattice can affect the pixel contrasts, which measure this coarsening, not physical sensor resolution alone.
- **Fusion already holds Sentinel-2's four bands.** Fusion is harmonized to Sentinel-2's blue, green, red and narrow near-infrared and fills gaps partly with Sentinel-2 and Landsat 8 data of those bands, sharpened to 3 m. The four-band contrasts include the mask; their gain can't be partitioned between the bands, their dates, processing, native pixels and the mask.
- **Time moves with the sensor.** Every view was acquired in the 90 days before the map date, while Fusion's image is of the map date, gap-filled, with the benchmark's look-ahead. The pixel and color contrasts hold the composite fixed; the composite's four, and EX2, move its sensor and its days together. Acquired before the map date isn't processed before it: Collection 1 was processed years later.
- **Neighboring pixels can stand for different windows,** and the network isn't told a pixel's window.
- **Geolocation.** Fusion follows PlanetScope's geometry; Collection 1 keeps its own. An offset could be more consequential for finer detail, and so affect the gains at 3 m and 10 m differently; its effect wasn't measured.
- **Viewing geometry.** Fusion's reflectance is nadir-adjusted; Level-2A's isn't.
- **The classification layer** can misclassify cloud, shadow and surface; a missed cloud in a pixel with few views passes into its median.
- **B8A is a 20 m band,** so S4 isn't a 10 m input throughout.
- **What colors measures:** six reflectance channels at their native 10 or 20 m, B08 among them, a broad near-infrared band that is neither red-edge nor short-wave infrared, so a gain can't be put down to particular wavelengths.
- **The labels follow Fusion's geometry,** drawn on the dataset's 3 m images, which may favor the 3 m input at boundaries.
- **The halves differ in more than heterogeneity,** in place and season (*The expectations*, EX1).
- **F3 isn't the near-infrared post's model:** its crops are drawn afresh each epoch, so its scores aren't compared with that post's.
- **A spatial holdout,** of quarters within the same places and dates, not of places or dates; it doesn't undo Fusion's or Level-2A's spatial processing.
- **Four places,** one network and one task; the four folds share most of their training pixels.

## The build, the runs and the figures

The fetch read the band windows and metadata. The build ran on CPU in 16 min 31 s, every check passing (R1 to R9): the composite with its views, windows and mask, the averaged image and the boundary flags compared with a second implementation at every pixel (R5, R6, R9), and the views of a sample of pixels audited from the stored files (R4); the offset, descriptive, has no second implementation. The 12 runs ran on an NVIDIA A100 80 GB, 2,667.5 to 2,773.4 s each, 9.09 GPU-hours in all against the plan's estimate of about 7.5, each with checks R10 to R13 passing, its records bound to the build's; the 2-D cross-entropy's CUDA forward has no deterministic implementation, which every run recorded. The analysis checked that every record binds to the one build. The figures were drawn on CPU from the tables and one frame, every value checked against a second file.


## Where the numbers come from

| In the post | From |
|---|---|
| +0.005, +0.008, +0.013 and every contrast | `runs/fold_level.csv`, recomputed from `runs/cell_level.csv` |
| 0.463 | `runs/fold_level.csv`, the F3 model's mIoU |
| −0.001 at epoch 20; the pooled and 156-quarter values | `runs/fold_level.csv`'s sensitivities |
| per-class values; boundary −0.002 and interior +0.010 | `runs/fold_level.csv` |
| the expectations' folds (this note) | `runs/expectations.json` |
| 93% | `runs/cell_level.csv`'s labeled pixels by window, one row per test quarter |
| 79% to 93% | `runs/boundary.csv` |
| +0.0205, Fengcheng (this note) | `runs/cell_level.csv`, F3 − F10 per quarter in the other half |
| 69 images; 1.4 to 7.25 m and 9.5 m | `runs/offsets.csv` |
| impervious −0.011 in the trade; 0.001 | `runs/fold_level.csv` |
| 99% | `figures/figures.json` |

`tests/test_pixels_or_colors_numbers.py` checks each against the files.

## Licences

Code: MIT. Figures and tables: CC BY-SA 4.0. This note and the README: CC BY-NC-ND 4.0. Planet Fusion © 2021 Planet Labs Inc. / DynamicEarthNet (Toker et al. 2022) · CC BY-SA 4.0 · modified. Contains modified Copernicus Sentinel data 2017–2019.
