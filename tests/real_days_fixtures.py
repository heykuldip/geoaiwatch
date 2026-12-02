"""Synthetic data for the real-days post's tests.

Daily PF-SR and PF-QA files and monthly labels on 16 x 16 tiles in 8 x 8 quarters, in the
dataset's layout, and the gap-filling post's three reference tables computed from them directly,
pixel by pixel. Planted cases: pixels with no, one, an odd and an even number of fully-actual
days in a block, PF-SR values outside 1..10,000, a label-date quarter fully actual and one
entirely filled, and label pixels that aren't one-hot.
"""
from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "posts" / "2026-12-real-days" / "scripts"
TILE, QUARTER = 16, 8
GRID = Affine(3.0, 0.0, 5e5, 0.0, -3.0, 3.3e6)
ZONES = {"6466_3380_13": ("48N", 32648), "6730_3430_13": ("50N", 32650),
         "6813_3313_13": ("50N", 32650), "7026_3201_13": ("52N", 32652)}
AOI = {"6466_3380_13": "6466_3380_13_48N", "6730_3430_13": "6730_3430_13_50N",
       "6813_3313_13": "6813_3313_13_50N", "7026_3201_13": "7026_3201_13-52N"}
CLASS_BANDS = ["impervious", "agriculture", "forest_veg", "wetlands", "soil", "water", "snow_ice"]


def modules():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import real_days_build as B
    import real_days_design as D
    return D, B


def small_design(places: int = 2, last: dt.date = dt.date(2018, 6, 1), **change):
    """The design on 16 x 16 tiles, with fewer places and label dates unless asked."""
    D, _ = modules()
    q = QUARTER
    ld = D.label_dates(D.LABEL_FIRST, last)
    d = dataclasses.replace(D.DESIGN, places=D.DESIGN.places[:places], label_dates=ld,
                            tile=TILE, quarter=q, min_support=2,
                            quarters=(("NW", 0, 0), ("NE", 0, q), ("SW", q, 0), ("SE", q, q)))
    return dataclasses.replace(d, n_days=len(d.days), n_frames=len(ld) * places, **change)


@dataclasses.dataclass
class Data:
    qa: dict       # cube -> (days, 3, T, T) int16
    sr: dict       # cube -> (days, 4, T, T) int16, as on disk
    label: dict    # (cube, date) -> (7, T, T) uint8


def make_data(design, seed: int = 0) -> Data:
    rng = np.random.default_rng(seed)
    n, shape = len(design.days), (TILE, TILE)
    index = {d: t for t, d in enumerate(design.days)}
    qa, sr, label = {}, {}, {}
    for k, p in enumerate(design.places):
        a = np.zeros((n, 3) + shape, np.int16)
        for t in range(n):
            share = rng.choice([0.0, 0.3, 0.7, 1.0])
            actual = rng.random(shape) < share
            a[t, 0] = np.where(actual, 1, np.where(rng.random(shape) < 0.5, 100,
                                                    rng.integers(2, 100, shape)))
            a[t, 1] = np.where(actual, 0, rng.integers(-60, 61, shape))
            a[t, 2] = rng.choice(np.array([1, 2, 3, 4, 5, 6, 7, -999]), shape)
        a[:, 0, 0, 0] = 100                              # fully actual on no day
        a[:, 0, 0, 1] = 1                                # fully actual every day
        for d in design.label_dates:                      # one actual day in block 1-30
            for b, (lo, hi) in enumerate(design.blocks):
                days = [index[x] for x in design.block_days(d, (lo, hi))]
                a[days, 0, 0, 2] = 100
                a[days[: b + 1], 0, 0, 2] = 1             # 1, 2 and 3 days in turn
        first = design.label_dates[0]
        a[index[first], 0, :QUARTER, :QUARTER] = 1        # NW fully actual on the first frame
        a[index[first], 0, QUARTER:, QUARTER:] = 100      # SE entirely filled
        qa[p.cube] = a
        s = rng.integers(0, 4000, (n, 4) + shape).astype(np.int16)
        s[:, :, 1, 1] = 100                               # ties
        s[3, 2, 2, 2] = 0
        s[5, 0, 2, 3] = 12000                             # outside 1..10,000
        sr[p.cube] = s
        for d in design.label_dates:
            lab = rng.choice([1, 2, 0, 4, 5], shape)      # the five retained classes,
            for i, c in enumerate((1, 2, 0, 4, 5)):       # two pixels each in every quarter
                for _, r, cc in design.quarters:
                    lab[r: r + 2, cc + i] = c
            hot = np.zeros((7,) + shape, np.uint8)
            for c in range(7):
                hot[c][lab == c] = 255
            hot[:, 7, 7] = 0                              # no class
            hot[3, 6, 6] = 255                            # two classes
            label[(p.cube, d)] = hot
    return Data(qa, sr, label)


def sr_path(den: Path, cube: str, day: dt.date, product: str = "PF-SR") -> Path:
    return den / "planet" / ZONES[cube][0] / cube / product / f"{day:%Y-%m-%d}.tif"


def write_tif(path: Path, a: np.ndarray, epsg: int, **change) -> None:
    profile = dict(driver="GTiff", width=a.shape[-1], height=a.shape[-2], count=a.shape[0],
                   dtype=str(a.dtype), crs=f"EPSG:{epsg}", transform=GRID)
    profile.update(change)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as f:
        f.write(a.astype(profile["dtype"]))


def write_dataset(den: Path, design, data: Data) -> None:
    for p in design.places:
        epsg = ZONES[p.cube][1]
        for t, day in enumerate(design.days):
            write_tif(sr_path(den, p.cube, day), data.sr[p.cube][t], epsg)
            q = np.zeros((9, TILE, TILE), np.int16)
            q[:3] = data.qa[p.cube][t]
            write_tif(sr_path(den, p.cube, day, "PF-QA"), q, epsg, nodata=-1000)
        for day in design.label_dates:
            path = den / "planet" / "labels" / AOI[p.cube] / "Labels" / "Raster" / \
                f"{day:%Y_%m_%d}.tif"
            write_tif(path, data.label[(p.cube, day)], epsg)


def covered(design, data: Data, cube: str, day: dt.date, block) -> np.ndarray:
    index = {d: t for t, d in enumerate(design.days)}
    days = [index[day - dt.timedelta(days=k)] for k in range(block[0], block[1] + 1)]
    return (data.qa[cube][days, 0] == 1).any(axis=0)


def write_references(folder: Path, design, data: Data) -> dict:
    """windows.csv, block_coverage.csv and label_cells.csv, in the gap-filling post's form."""
    index = {d: t for t, d in enumerate(design.days)}
    win, blk, lab = [], [], []
    for p in design.places:
        for day in design.label_dates:
            cov = [covered(design, data, p.cube, day, b) for b in design.blocks]
            n = np.sum(cov, axis=0)
            l1 = data.qa[p.cube][index[day], 0]
            for q, r, c in design.quarters:
                s = (slice(r, r + QUARTER), slice(c, c + QUARTER))
                base = {"cube": p.cube, "place": p.name, "date": day.isoformat(), "quarter": q}
                for (a, b), m in zip(design.blocks, cov):
                    win.append({**base, "window": f"block_{a}_{b}", "complete": "true",
                                "n_pixels": QUARTER * QUARTER, "n_covered": int(m[s].sum())})
                blk.append({**base, "n_pixels": QUARTER * QUARTER,
                            **{f"n_blocks_{i}": int((n[s] == i).sum()) for i in range(4)}})
                lab.append({**base, "l1_all_1": "true" if (l1[s] == 1).all() else "false",
                            "l1_all_100": "true" if (l1[s] == 100).all() else "false"})
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, rows in (("windows", win), ("block_coverage", blk), ("label_cells", lab)):
        paths[name] = folder / f"{name}.csv"
        with open(paths[name], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    return paths


def counts(design, data: Data) -> dict:
    """The design's totals for the synthetic data."""
    index = {d: t for t, d in enumerate(design.days)}
    out = {"n_covered_all": 0, "fully_actual": 0, "entirely_filled": 0, "other": 0}
    for p in design.places:
        for day in design.label_dates:
            n = np.sum([covered(design, data, p.cube, day, b) for b in design.blocks], axis=0)
            l1 = data.qa[p.cube][index[day], 0]
            for _, r, c in design.quarters:
                s = (slice(r, r + QUARTER), slice(c, c + QUARTER))
                out["n_covered_all"] += int((n[s] == 3).all())
                key = "fully_actual" if (l1[s] == 1).all() else "entirely_filled" \
                    if (l1[s] == 100).all() else "other"
                out[key] += 1
    return out


def fitted(design, data: Data):
    """The design with the synthetic data's totals in place of the plan's."""
    c = counts(design, data)
    return dataclasses.replace(
        design, n_quarters=len(design.places) * len(design.label_dates) * 4,
        n_covered_all=c["n_covered_all"],
        statuses=(("fully_actual", c["fully_actual"]), ("entirely_filled", c["entirely_filled"]),
                  ("other", c["other"])))


def direct_composite(design, data: Data, cube: str, day: dt.date) -> tuple:
    """The composites and masks, pixel by pixel, from the arrays."""
    index = {d: t for t, d in enumerate(design.days)}
    vals = np.zeros((12, TILE, TILE), np.float64)
    masks = np.zeros((3, TILE, TILE), np.uint8)
    for b, (lo, hi) in enumerate(design.blocks):
        days = [index[day - dt.timedelta(days=k)] for k in range(lo, hi + 1)]
        for r in range(TILE):
            for c in range(TILE):
                use = [t for t in days if data.qa[cube][t, 0, r, c] == 1]
                if use:
                    masks[b, r, c] = 1
                    for j, disk in enumerate((2, 1, 0, 3)):
                        vals[4 * b + j, r, c] = np.median(data.sr[cube][use, disk, r, c])
    return vals, masks
