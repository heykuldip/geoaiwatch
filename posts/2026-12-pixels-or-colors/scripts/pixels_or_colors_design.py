"""Post 4's design values: the places, dates, windows, bands, arms, settings and the counts the
checks assert. The plan isn't published; these constants are its values, and they read no file.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

POST = Path(__file__).resolve().parents[1]
REPO = POST.parents[1]
RUNS = POST / "runs"
ARTIFACTS = POST / "artifacts"
AVAILABILITY = ARTIFACTS / "availability"
STORE = REPO / "data" / "pixels-or-colors"
PLAN = ARTIFACTS / "plan.json"
PLAN_MD = ARTIFACTS / "plan.md"
AMENDMENTS = ARTIFACTS / "amendments.json"
PLAN_SHA256 = "ff7ad2daf6423015aca9e43ac3fd1fc5155b82798e850632875f25676e73df8c"
PLAN_MD_SHA256 = "173d34da6ac9cfc75fc67da0fa0b4f3f356f335f3b6040ad16a2949b8e062583"
AMENDMENTS_SHA256 = "01b72cdbdeb1417ab86e8dbea11da39c47d03034d8c20a1c0d4f26c88f905207"

NEAR_INFRARED = REPO / "posts" / "2026-11-near-infrared"
REAL_DAYS = REPO / "posts" / "2026-12-real-days"
REFERENCES = {
    "items": AVAILABILITY / "items.csv",
    "fetch_audit": AVAILABILITY / "fetch_audit.json",
    "windows": AVAILABILITY / "windows.csv",
    "count_audit": AVAILABILITY / "count_audit.json",
    "counts": AVAILABILITY / "counts.sha256",
    "real_days_inputs": REAL_DAYS / "runs" / "inputs.sha256",
    "screen": NEAR_INFRARED / "artifacts" / "screen_result.json",
    "near_infrared_cells": NEAR_INFRARED / "runs" / "cell_level.csv",
}
ITEMS_CSV_SHA256 = "4679724a5843be033fcce837d6277c36b6885be242d2fd63864c7c8e501a6337"
LABELS_ZIP = "labels.zip"
# the TUM record's SHA-512 of labels.zip (its checksums.sha512)
LABELS_ZIP_SHA512 = ("0a31107b2f658f1c7f198fa65330a5a1a46d3617483922035b161639ec5ba30e"
                     "38e430a5c8f0a9bbb5c8c29557b378c941c3e8670cc70b31fdc340b2132f2d67")


@dataclasses.dataclass(frozen=True)
class Place:
    cube: str
    aoi: str
    name: str
    epsg: int


PLACES = (
    Place("6466_3380_13", "6466_3380_13_48N", "Renshou", 32648),
    Place("6730_3430_13", "6730_3430_13_50N", "Fengcheng", 32650),
    Place("6813_3313_13", "6813_3313_13_50N", "Yangzhou", 32650),
    Place("7026_3201_13", "7026_3201_13-52N", "Andong", 32652),
)
MAP_DATES = tuple(dt.date(y, m, 1) for y in (2018, 2019) for m in range(1, 13))
FIRST_REAL_DAYS_LABEL = dt.date(2018, 4, 1)      # the first label the real-days post hashed
WINDOWS = (30, 60, 90)
STRICT = (4, 5, 6)
KEPT = {"6466_3380_13": 146, "6730_3430_13": 296, "6813_3313_13": 296, "7026_3201_13": 147}

BANDS_10 = ("B02", "B03", "B04", "B08")
BANDS_20 = ("B05", "B06", "B07", "B8A", "B11", "B12")
BANDS = BANDS_10 + BANDS_20
PIXEL_M = {**{b: 10 for b in BANDS_10}, **{b: 20 for b in BANDS_20}}
BASELINE_MAJOR = "05"
DN_VALID = (1, 32_767)
SR_SCALE = 10_000
SR_VALID = (1, 10_000)
FUSION_DISK = ("blue", "green", "red", "nir")
FUSION_ORDER = ("red", "green", "blue", "nir")
FUSION_FROM_DISK = (2, 1, 0, 3)

# the 15 channels, in order; the arms use the first 4, 9 or 15
CHANNELS = ("fusion_red", "fusion_green", "fusion_blue", "fusion_nir",
            "B04", "B03", "B02", "B8A", "mask", "B05", "B06", "B07", "B08", "B11", "B12")
ARMS = {"F3": ("3 m", 4), "F10": ("averaged", 4), "F3+S4": ("3 m", 9),
        "F10+S4": ("averaged", 9), "F3+S10": ("3 m", 15), "F10+S10": ("averaged", 15)}

# columns, then rows, whose centres lie on a 10 m and on a 20 m edge (R6)
EDGES = {"6466_3380_13": ((103, 102), (52, 51)), "6730_3430_13": ((103, 102), (51, 51)),
         "6813_3313_13": ((102, 103), (51, 51)), "7026_3201_13": ((102, 103), (51, 51))}
# test quarters with every pixel covered within each window (R7), by fold and place at 30 days
COVERED_ALL = {30: 156, 60: 265, 90: 327}
COVERED_30_FOLDS = {"NW": 35, "NE": 40, "SW": 33, "SE": 48}
COVERED_30_PLACES = {"6466_3380_13": 38, "6730_3430_13": 39, "6813_3313_13": 50,
                     "7026_3201_13": 29}
OFFSET_FRAMES = {"6466_3380_13": 21, "6730_3430_13": 14, "6813_3313_13": 22, "7026_3201_13": 12}

R4_SAMPLE = 4_096
R4_PER_STRATUM = 64
BOUNDARY_SQUARE = 7
CLASSES = ("agriculture", "forest_veg", "impervious", "soil", "water")
IGNORE = 255
MIN_SUPPORT = 1_024
FOLDS = ("NW", "NE", "SW", "SE")
SEEDS = (0, 1, 2)
RECESS = 32
CROP = 256
CROPS_PER_FRAME = 8
BATCH = 16
BATCHES_PER_EPOCH = 48
EPOCHS = 120
EVALUATION_EPOCHS = (20, 40, 80, 120)
PRIMARY_EPOCH = 120
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
THRESHOLD = 0.02

CHECKS = tuple(f"R{i}" for i in range(1, 15))
EXPECTATIONS = ("EX1", "EX2", "EX3", "EX4")
