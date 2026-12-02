"""Post 3's design: the values fixed before any composite was built or any model trained.

The plan that fixed them stays private; METHOD.md quotes what was fixed in advance, and the
checks keep the plan's names, R1 to R12 and EX1 to EX4.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

POST = Path(__file__).resolve().parents[1]
REPO = POST.parents[1]
RUNS = POST / "runs"
PLAN = POST / "artifacts" / "plan.json"
AMENDMENTS = POST / "artifacts" / "amendments.json"
PLAN_SHA256 = "d174849880c07a9eb278f3d719960c01d0716db3c3eaf4f702c4f753818c92b0"
AMENDMENTS_SHA256 = "b1869868efe765002d10f5a0b265cb76435bdc15acd97a11ba0889ad578a2d57"

GAP = REPO / "posts" / "2026-11-gap-filling" / "runs"
REFERENCES = {"windows": GAP / "windows.csv", "block_coverage": GAP / "block_coverage.csv",
              "label_cells": GAP / "label_cells.csv"}
SCREEN = REPO / "posts" / "2026-11-near-infrared" / "artifacts" / "screen_result.json"
STORE = REPO / "data" / "real-days"

FIRST_DAY, LAST_DAY = dt.date(2018, 1, 1), dt.date(2019, 12, 31)
LABEL_FIRST, LABEL_LAST = dt.date(2018, 4, 1), dt.date(2019, 12, 1)
LEFT_OUT = (dt.date(2018, 1, 1), dt.date(2018, 2, 1), dt.date(2018, 3, 1))
BLOCKS = ((1, 30), (31, 60), (61, 90))
DAYS_READ = 700

SR_TO_RGBN = (2, 1, 0, 3)          # PF-SR is blue, green, red, NIR on disk
BAND_NAMES = ("red", "green", "blue", "nir")
SR_SCALE = 10_000
SR_VALID = (1, 10_000)
NODATA = -1000
L1_RANGE, L2_RANGE = (1, 100), (-900, 900)
L3_CODES = (1, 2, 3, 4, 5, 6, 7, -999)
IGNORE = 255

ARMS = (("baseline", 4), ("h30", 9), ("h60", 14), ("h90", 19))
N_CHANNELS = 19
FOLDS = ("NW", "NE", "SW", "SE")
SEEDS = (0, 1, 2)
RECESS = 32
CROP, CROPS_PER_FRAME, BATCH, BATCHES_PER_EPOCH = 256, 8, 16, 42
EPOCHS, EVAL_EPOCHS, PRIMARY_EPOCH = 120, (20, 40, 80, 120), 120
LR, WEIGHT_DECAY = 1e-4, 1e-4
THRESHOLD = 0.020

R4_SEED, R4_SAMPLE, R4_PER_KIND = 2026, 4096, 64
CHECKS = tuple(f"R{i}" for i in range(1, 13))

EXPECTATIONS = (
    ("EX1", "Adding history improves on the baseline: the ΔmIoU over the baseline is positive "
            "for each of H30, H60 and H90."),
    ("EX2", "H90's ΔmIoU over the baseline is at least +0.020."),
    ("EX3", "The increments diminish as older blocks are added: the first increment is larger "
            "than the second, and the second is larger than the third."),
    ("EX4", "Agriculture and forest_veg each gain at least +0.020 IoU from H90 over the "
            "baseline."),
)


@dataclasses.dataclass(frozen=True)
class Place:
    cube: str
    name: str


def label_dates(first: dt.date = LABEL_FIRST, last: dt.date = LABEL_LAST) -> tuple:
    out, d = [], first
    while d <= last:
        out.append(d)
        d = dt.date(d.year + d.month // 12, d.month % 12 + 1, 1)
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class Design:
    places: tuple = (Place("6466_3380_13", "Renshou"), Place("6730_3430_13", "Fengcheng"),
                     Place("6813_3313_13", "Yangzhou"), Place("7026_3201_13", "Andong"))
    label_dates: tuple = label_dates()
    blocks: tuple = BLOCKS
    tile: int = 1024
    quarter: int = 512
    quarters: tuple = (("NW", 0, 0), ("NE", 0, 512), ("SW", 512, 0), ("SE", 512, 512))
    classes: tuple = ("agriculture", "forest_veg", "impervious", "soil", "water")
    sr_bands: int = 4
    qa_bands: int = 9
    dtype: str = "int16"
    label_bands: int = 7
    min_support: int = 1024
    n_days: int = DAYS_READ
    n_frames: int = 84
    n_quarters: int = 336
    n_covered_all: int = 269
    statuses: tuple = (("fully_actual", 60), ("entirely_filled", 211), ("other", 65))

    def block_days(self, day: dt.date, block: tuple) -> tuple:
        a, b = block
        return tuple(day - dt.timedelta(days=k) for k in range(b, a - 1, -1))

    @property
    def days(self) -> tuple:
        out = set(self.label_dates)
        for d in self.label_dates:
            for b in self.blocks:
                out.update(self.block_days(d, b))
        return tuple(sorted(out))

    def slices(self) -> dict:
        q = self.quarter
        return {k: (slice(r, r + q), slice(c, c + q)) for k, r, c in self.quarters}


DESIGN = Design()
