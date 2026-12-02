"""Build the composites of fully-actual days, with checks R1 to R7.

    python posts/2026-12-real-days/scripts/real_days_build.py --check-inputs
    python posts/2026-12-real-days/scripts/real_days_build.py

Each place's days are read once, in date order; each file's bytes are hashed and decoded from
memory, so runs/inputs.sha256 holds the hashes of the bytes used. At each label date, each
block's composite is the per-pixel median of PF-SR over the pixel's fully-actual days, with a
mask, and nothing else. The store holds one file a frame, an uncompressed .npz with fixed
timestamps, so its bytes depend on its arrays alone: the label-date PF-SR as on disk, the twelve
composite bands, the three masks and the label. runs/composites.sha256 lists their SHA-256.
Nothing is written unless every check passes.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_days_design as D  # noqa: E402
from geoaiwatch import config, labels  # noqa: E402

DATE_RE = re.compile(r"(\d{4})[-_](\d{2})[-_](\d{2})")
UNREADABLE = (RasterioError, OSError)
BIG = np.iinfo(np.int32).max
RGBN_ON_DISK = {"red": 2, "green": 1, "blue": 0, "nir": 3}
OUTPUTS = ("inputs.sha256", "composites.sha256", "composite_audit.json", "coverage_by_class.csv")
SHARED = tuple(D.REPO / "src" / "geoaiwatch" / n for n in ("__init__.py", "config.py", "labels.py"))
CODE_FILES = (Path(__file__), Path(D.__file__)) + SHARED
QUARTER_NAMES = ("NW", "NE", "SW", "SE")
SHA_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
WINDOW_RE = re.compile(r"(nested_\d+|block_\d+_\d+)")


class CheckFailed(RuntimeError):
    def __init__(self, check: str, problems):
        self.check = check
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        shown = "; ".join(self.problems[:20])
        more = f" (and {len(self.problems) - 20} more)" if len(self.problems) > 20 else ""
        super().__init__(f"{check} failed: {shown}{more}")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_once(path: Path) -> tuple:
    """A file's bytes and their SHA-256, so what is checked is what is hashed."""
    raw = Path(path).read_bytes()
    return raw, hashlib.sha256(raw).hexdigest()


def code_hashes(files) -> dict:
    return {relative(f, D.REPO): sha256(f) for f in files}


def code_record_problems(code: dict, files, counted: bool) -> list:
    """What a stage's code record lacks: exactly the files the stage hashes, each with a SHA-256,
    and, for a stage that counts, its commit and a clean tree."""
    code = code if isinstance(code, dict) else {}
    want = {relative(f, D.REPO) for f in files}
    got = code.get("files")
    out = []
    if not isinstance(got, dict) or set(got) != want or \
            not all(isinstance(v, str) and SHA_RE.fullmatch(v) for v in got.values()):
        shown = sorted(got) if isinstance(got, dict) else got
        out.append(f"code files {shown}, not {sorted(want)}")
    if counted and (not COMMIT_RE.fullmatch(str(code.get("commit")))
                    or code.get("clean") is not True):
        out.append(f"commit {code.get('commit')}, clean {code.get('clean')}")
    return out


def differing(a: dict, b: dict) -> list:
    """Files two stages both hashed, with different SHA-256."""
    return [f for f in sorted(set(a) & set(b)) if a[f] != b[f]]


def status_of(row: dict) -> str:
    """A quarter's label-date status from the gap-filling post's label_cells.csv flags."""
    return "fully_actual" if row["l1_all_1"] == "true" else \
        "entirely_filled" if row["l1_all_100"] == "true" else "other"


def covered_all_of(row: dict) -> bool:
    return int(row["n_blocks_3"]) == int(row["n_pixels"])


# inventory and headers (R1, R2)

def name_date(name: str) -> dt.date | None:
    m = DATE_RE.fullmatch(Path(name).stem)
    if m is None:
        return None
    try:
        return dt.date(*map(int, m.groups()))
    except ValueError:
        return None


def files_by_day(folder: Path) -> dict:
    out = {}
    if folder.is_dir():
        for f in sorted(folder.iterdir()):
            day = name_date(f.name) if f.suffix.lower() in (".tif", ".tiff") else None
            if day is not None:
                out.setdefault(day, []).append(f)
    return out


def inventory(design, planet: Path) -> dict:
    """R1: one PF-SR and one PF-QA file per place for each day read."""
    problems, files = [], {}
    for p in design.places:
        try:
            root = config.cube_dir(p.cube, planet)
        except FileNotFoundError as e:
            problems.append(str(e))
            continue
        files[p.cube] = {}
        for product in ("PF-SR", "PF-QA"):
            by_day = files_by_day(root / product)
            for day in design.days:
                fs = by_day.get(day, [])
                if len(fs) != 1:
                    problems.append(f"{p.cube} {product} {day}: {len(fs)} files")
                else:
                    files[p.cube].setdefault(day, {})[product] = fs[0]
    if problems:
        raise CheckFailed("R1", problems)
    return files


def header_problems(src, design, product: str, ref=None) -> list:
    bands = design.sr_bands if product == "PF-SR" else design.qa_bands
    out = []
    if src.count != bands:
        out.append(f"{src.count} bands")
    if set(src.dtypes) != {design.dtype}:
        out.append(f"data types {sorted(set(src.dtypes))}")
    if (src.height, src.width) != (design.tile, design.tile):
        out.append(f"{src.height} x {src.width} pixels")
    if product == "PF-QA" and (src.nodata is None or
                               any(v is None or v != D.NODATA for v in src.nodatavals)):
        out.append(f"nodata {src.nodata}")
    if ref is not None and (src.crs != ref[0] or src.transform != ref[1]):
        out.append("a CRS or transform other than the place's")
    return out


def headers(design, files: dict) -> dict:
    """R1 on every file's header, before any pixel is read; returns each place's grid."""
    unreadable, bad, grids = [], [], {}
    for p in design.places:
        ref = None
        for day in design.days:
            for product in ("PF-SR", "PF-QA"):
                path = files[p.cube][day][product]
                try:
                    with rasterio.open(path) as s:
                        bad += [f"{p.cube} {product} {path.name}: {x}"
                                for x in header_problems(s, design, product, ref)]
                        if ref is None:
                            ref = (s.crs, s.transform)
                except UNREADABLE as e:
                    unreadable.append(f"{p.cube} {product} {path.name}: unreadable ({e})")
        grids[p.cube] = ref
    if unreadable or bad:
        raise CheckFailed("R1", unreadable + bad)
    return grids


def label_files(design, labels_root: Path) -> dict:
    """R2: the one label raster of each frame."""
    problems, out = [], {}
    for p in design.places:
        try:
            folder = config.label_dir(p.cube, labels_root)
        except FileNotFoundError as e:
            problems.append(str(e))
            continue
        by_day = {}
        for f in sorted(folder.rglob("*.tif")):
            name = labels.parse_date(f)
            if name is not None:
                by_day.setdefault(name, []).append(f)
        for day in design.label_dates:
            fs = by_day.get(day.isoformat(), [])
            if len(fs) != 1:
                problems.append(f"{p.cube} label {day}: {len(fs)} files")
            else:
                out[(p.cube, day)] = fs[0]
    if problems:
        raise CheckFailed("R2", problems)
    return out


def decode_label(raw: np.ndarray, classes) -> np.ndarray:
    """Seven-band one-hot to the retained classes, renumbered, and the ignore code, as
    geoaiwatch.labels reads and remaps it."""
    hot = raw == 255
    n = hot.sum(axis=0)
    lab = np.where(n == 1, hot.argmax(axis=0), D.IGNORE)
    out = np.full(lab.shape, D.IGNORE, np.int16)
    for new, name in enumerate(classes):
        out[lab == config.CLASS_BANDS.index(name)] = new
    return out


def read_label(path: Path, design, grid) -> tuple:
    """R2 on one label raster, read once: its SHA-256 and the decoded label."""
    try:
        raw = Path(path).read_bytes()
        with MemoryFile(raw) as m, m.open() as s:
            bad = []
            if s.count != design.label_bands:
                bad.append(f"{s.count} bands")
            if set(s.dtypes) != {"uint8"}:
                bad.append(f"data types {sorted(set(s.dtypes))}")
            if (s.height, s.width) != (design.tile, design.tile):
                bad.append(f"{s.height} x {s.width} pixels")
            if s.crs != grid[0] or s.transform != grid[1]:
                bad.append("a CRS or transform other than the place's PF-SR")
            if bad:
                raise CheckFailed("R2", [f"{path.name}: {x}" for x in bad])
            a = s.read()
    except UNREADABLE as e:
        raise CheckFailed("R2", f"{path.name}: unreadable ({e})") from e
    if not np.isin(a, (0, 255)).all():
        raise CheckFailed("R2", f"{path.name}: values other than 0 and 255")
    return hashlib.sha256(raw).hexdigest(), decode_label(a, design.classes)


def read_file(path: Path, design, product: str, grid, bands) -> tuple:
    try:
        raw = Path(path).read_bytes()
        with MemoryFile(raw) as m, m.open() as s:
            bad = header_problems(s, design, product, grid)
            if bad:
                raise CheckFailed("R1", [f"{product} {path.name}: {x}" for x in bad])
            a = s.read(bands)
    except UNREADABLE as e:
        raise CheckFailed("R1", f"{product} {path.name}: unreadable ({e})") from e
    return hashlib.sha256(raw).hexdigest(), a


def code_problems(qa: np.ndarray) -> list:
    """R1: L1 in 1..100, L2 in -900..900, L3 in 1..7 or -999, and no nodata in layers 1-3."""
    l1, l2, l3 = qa
    out = []
    if (qa == D.NODATA).any():
        out.append("the nodata code in layers 1-3")
    for name, a, ok in (("L1", l1, (l1 >= D.L1_RANGE[0]) & (l1 <= D.L1_RANGE[1])),
                        ("L2", l2, (l2 >= D.L2_RANGE[0]) & (l2 <= D.L2_RANGE[1])),
                        ("L3", l3, np.isin(l3, D.L3_CODES))):
        if not (ok | (a == D.NODATA)).all():
            out.append(f"{name} codes outside its range")
    return out


# the definitions

def fully_actual(qa: np.ndarray) -> np.ndarray:
    """Not nodata, and L1 == 1; qa holds layers 1-3 on its first axis but one."""
    l1, l2, l3 = qa[..., 0, :, :], qa[..., 1, :, :], qa[..., 2, :, :]
    return (l1 != D.NODATA) & (l2 != D.NODATA) & (l3 != D.NODATA) & (l1 == 1)


def composite(sr: np.ndarray, fa: np.ndarray) -> tuple:
    """Per pixel and band, the median of PF-SR's codes over the pixel's fully-actual days, the
    mean of the middle two for an even number; red, green, blue and NIR, 0 where no day is
    fully actual. sr: (days, 4, H, W) as on disk; fa: (days, H, W)."""
    k = fa.sum(axis=0)
    covered = k > 0
    lo = (np.maximum(k, 1) - 1) // 2
    hi = np.maximum(k, 1) // 2
    out = np.zeros((4,) + k.shape, np.float32)
    for j, b in enumerate(D.SR_TO_RGBN):
        v = sr[:, b].astype(np.int32)
        v[~fa] = BIG
        v.sort(axis=0)
        a = np.take_along_axis(v, lo[None], 0)[0].astype(np.int64)
        c = np.take_along_axis(v, hi[None], 0)[0].astype(np.int64)
        out[j] = np.where(covered, (a + c) / 2.0, 0.0).astype(np.float32)
    return out, covered.astype(np.uint8), k


def independent_check(sr, qa, values, mask, seed) -> list:
    """R4: coverage from the codes on every pixel, and each sampled pixel's composite from its
    own days, one pixel at a time."""
    l1, l2, l3 = qa[:, 0], qa[:, 1], qa[:, 2]
    ok = (l1 == 1) & (l1 != D.NODATA) & (l2 != D.NODATA) & (l3 != D.NODATA)
    out = []
    want_mask = ok.any(axis=0).astype(np.uint8)
    if mask.dtype != np.uint8 or not np.array_equal(mask, want_mask):
        out.append(f"mask differs on {int((mask != want_mask).sum())} pixels, or isn't uint8")
    n = ok.sum(axis=0).ravel()
    rng = np.random.default_rng(seed)
    picks = [rng.choice(n.size, size=min(D.R4_SAMPLE, n.size), replace=False)]
    for kind in (n == 0, n == 1, (n > 1) & (n % 2 == 1), (n > 0) & (n % 2 == 0)):
        idx = np.flatnonzero(kind)
        if idx.size:
            picks.append(rng.choice(idx, size=min(D.R4_PER_KIND, idx.size), replace=False))
    w = mask.shape[1]
    bands = [RGBN_ON_DISK[b] for b in D.BAND_NAMES]
    for p in np.unique(np.concatenate(picks)).tolist():
        r, c = divmod(p, w)
        c1, c2, c3 = l1[:, r, c].tolist(), l2[:, r, c].tolist(), l3[:, r, c].tolist()
        days = [t for t in range(len(c1)) if c1[t] == 1 and -1000 not in (c1[t], c2[t], c3[t])]
        got = values[:, r, c].astype(np.float64)
        if not days:
            if mask[r, c] != 0 or got.any():
                out.append(f"pixel ({r}, {c}): no fully-actual day, but covered or non-zero")
            continue
        want = np.median(sr[days][:, bands, r, c].astype(np.float64), axis=0)
        if mask[r, c] != 1 or not np.array_equal(got, want):
            out.append(f"pixel ({r}, {c}): {got.tolist()} against {want.tolist()}")
    return out


def range_counts(sr: np.ndarray, fa=None) -> dict:
    """Values outside PF-SR's valid range, per band; over fully-actual pixel-days if fa given."""
    out = {}
    for name in D.BAND_NAMES:
        v = sr[..., RGBN_ON_DISK[name], :, :]
        keep = np.ones(v.shape, bool) if fa is None else fa
        out[name] = {"below": int(((v < D.SR_VALID[0]) & keep).sum()),
                     "above": int(((v > D.SR_VALID[1]) & keep).sum())}
    return out


# the reference tables (R5, R6)

def read_csv(raw: bytes) -> list:
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))


def reference_domain(design) -> tuple:
    """The gap-filling post's label dates, the first of each month of 2018 and 2019, and the
    plan's places. Rows there but outside this post's frames are left aside; others are refused."""
    dates = {dt.date(y, m, 1).isoformat() for y in (2018, 2019) for m in range(1, 13)}
    cubes = {p.cube for p in D.DESIGN.places} | {p.cube for p in design.places}
    return dates, cubes


def row_problems(name: str, r: dict, dates: set, cubes: set) -> list:
    out = []
    if r.get("cube") not in cubes or r.get("date") not in dates or \
            r.get("quarter") not in QUARTER_NAMES:
        out.append("a key outside the gap-filling post's places, label dates and quarters")
    if name == "windows" and not WINDOW_RE.fullmatch(r.get("window") or ""):
        out.append(f"window {r.get('window')!r}")
    if name == "windows" and r.get("complete") not in ("true", "false"):
        out.append(f"complete {r.get('complete')!r}, not true or false")
    if name == "label_cells" and not {r.get("l1_all_1"), r.get("l1_all_100")} <= {"true", "false"}:
        out.append("a status flag other than true or false")
    fields = {"windows": ("n_pixels", "n_covered") if r.get("complete") == "true" else (),
              "block_coverage": ("n_pixels", "n_blocks_0", "n_blocks_1", "n_blocks_2",
                                 "n_blocks_3")}.get(name, ())
    for f in fields:
        if not (r.get(f) or "").isdigit():
            out.append(f"{f} {r.get(f)!r} isn't a count")
    return out


def references(design, paths: dict) -> tuple:
    """The gap-filling post's tables, each read once and hashed from the bytes parsed, keyed by
    place, date and quarter for this post's frames, with no key missing, extra or repeated."""
    keys = {(p.cube, d.isoformat(), q) for p in design.places for d in design.label_dates
            for q, _, _ in design.quarters}
    wanted = {f"block_{a}_{b}" for a, b in design.blocks}
    dates, cubes = reference_domain(design)
    out, hashes, problems = {}, {}, []
    for name in ("windows", "block_coverage", "label_cells"):
        path = Path(paths[name])
        raw, hashes[name] = read_once(path)
        got = {}
        for i, r in enumerate(read_csv(raw), start=2):
            bad = row_problems(name, r, dates, cubes)
            if bad:
                problems += [f"{path.name} line {i}: {x}" for x in bad]
                continue
            k = (r["cube"], r["date"], r["quarter"])
            if k not in keys:
                continue
            if name == "windows":
                if r["window"] not in wanted:
                    continue
                if r["complete"] != "true":
                    problems.append(f"{path.name} line {i}: {k} {r['window']} not complete")
                k = k + (r["window"],)
            if k in got:
                problems.append(f"{path.name}: {k} repeated")
            got[k] = r
        need = keys if name != "windows" else {k + (w,) for k in keys for w in wanted}
        problems += [f"{path.name}: {k} missing" for k in sorted(need - set(got))]
        out[name] = got
    if problems:
        raise CheckFailed("R6", problems)
    return out, hashes


def screen_check(design, path: Path) -> str:
    """The near-infrared post's screen, read once: its retained classes are the design's, in
    order, and its places include the design's. Returns the SHA-256 of the bytes checked."""
    raw, h = read_once(path)
    try:
        res = json.loads(raw)
        classes = list(res["retained_classes"])
        places = {config.strip_zone(a) for a in res["eligible_aois"]}
    except (ValueError, KeyError, TypeError) as e:
        raise CheckFailed("R2", f"{Path(path).name}: unreadable ({e})") from e
    if classes != list(design.classes) or not {p.cube for p in design.places} <= places:
        raise CheckFailed("R2", f"{Path(path).name}: classes {classes} or places "
                                f"{sorted(places)} aren't the design's")
    return h


def reference_totals(design, refs: dict) -> dict:
    """R6's totals from the reference tables alone."""
    cov = sum(int(r["n_blocks_3"]) == int(r["n_pixels"]) for r in refs["block_coverage"].values())
    status = {"fully_actual": 0, "entirely_filled": 0, "other": 0}
    for r in refs["label_cells"].values():
        status[status_of(r)] += 1
    got = {"quarters": len(refs["label_cells"]), "covered_all": cov, **status}
    want = {"quarters": design.n_quarters, "covered_all": design.n_covered_all,
            **dict(design.statuses)}
    if got != want:
        raise CheckFailed("R6", f"the reference tables give {got}, not {want}")
    return got


def frame_checks(design, cube: str, day: dt.date, l1: np.ndarray, masks: np.ndarray,
                 label: np.ndarray, refs: dict) -> dict:
    """R5, R6 and R7 for one frame, quarter by quarter."""
    r5, r6, r7, rows = [], [], [], []
    for q, sl in design.slices().items():
        key = (cube, day.isoformat(), q)
        m = masks[:, sl[0], sl[1]].astype(np.int64)
        for i, (a, b) in enumerate(design.blocks):
            ref = int(refs["windows"][key + (f"block_{a}_{b}",)]["n_covered"])
            if int(m[i].sum()) != ref:
                r5.append(f"{key} block {a}-{b}: {int(m[i].sum())} covered, not {ref}")
        nb = m.sum(axis=0)
        bc = refs["block_coverage"][key]
        for i in range(len(design.blocks) + 1):
            if int((nb == i).sum()) != int(bc[f"n_blocks_{i}"]):
                r5.append(f"{key}: {int((nb == i).sum())} pixels in {i} blocks, "
                          f"not {bc[f'n_blocks_{i}']}")
        v = l1[sl]
        all1, all100 = bool((v == 1).all()), bool((v == 100).all())
        lc = refs["label_cells"][key]
        if (all1, all100) != (lc["l1_all_1"] == "true", lc["l1_all_100"] == "true"):
            r6.append(f"{key}: status flags ({all1}, {all100}) differ from label_cells.csv")
        cov3 = bool((nb == len(design.blocks)).all())
        if cov3 != (int(bc[f"n_blocks_{len(design.blocks)}"]) == int(bc["n_pixels"])):
            r6.append(f"{key}: coverage in all blocks differs from block_coverage.csv")
        support = np.bincount(label[sl].ravel()[label[sl].ravel() != D.IGNORE],
                              minlength=len(design.classes))[:len(design.classes)]
        r7 += [f"{key} {c}: {int(n)} pixels" for c, n in zip(design.classes, support)
               if n < design.min_support]
        status = "fully_actual" if all1 else "entirely_filled" if all100 else "other"
        rows.append({"quarter": q, "status": status, "covered_all": cov3,
                     "covered": [int(x.sum()) for x in m],
                     "support": [int(x) for x in support]})
    for check, bad in (("R5", r5), ("R6", r6), ("R7", r7)):
        if bad:
            raise CheckFailed(check, bad)
    return rows


# one place

def place_pass(design, index: int, files: dict, labels: dict, grid, refs: dict, store: Path,
               log=print) -> dict:
    """The place's days in date order, each file read once; at each label date, its frame."""
    p = design.places[index]
    t0 = time.time()
    ring, hashes, frames = {}, [], []
    lost = {(b, n): 0 for b in range(len(design.blocks)) for n in range(len(design.classes))}
    true = {n: 0 for n in range(len(design.classes))}
    for day in design.days:
        f = files[p.cube][day]
        hq, qa = read_file(f["PF-QA"], design, "PF-QA", grid, [1, 2, 3])
        bad = code_problems(qa)
        if bad:
            raise CheckFailed("R1", [f"{p.cube} {f['PF-QA'].name}: {x}" for x in bad])
        hs, sr = read_file(f["PF-SR"], design, "PF-SR", grid, [1, 2, 3, 4])
        hashes += [(hs, f["PF-SR"]), (hq, f["PF-QA"])]
        ring[day] = (sr, qa, f["PF-SR"].name, f["PF-QA"].name)
        for old in [d for d in ring if (day - d).days > design.blocks[-1][1]]:
            del ring[old]
        if day not in design.label_dates:
            continue
        frames.append(frame(design, index, day, ring, labels, grid, refs, store, lost, true))
        hashes.append((frames[-1].pop("label_sha256"), labels[(p.cube, day)]))
    log(f"{p.cube}: {len(design.days)} days, {len(frames)} frames, {time.time() - t0:.0f} s")
    return {"cube": p.cube, "frames": frames, "hashes": hashes, "lost": lost, "true": true,
            "seconds": round(time.time() - t0, 1)}


def frame(design, index, day, ring, labels, grid, refs, store, lost, true) -> dict:
    p = design.places[index]
    sr_day, qa_day = ring[day][0], ring[day][1]
    blocks, values, masks, all_days = [], [], [], []
    for i, blk in enumerate(design.blocks):
        days = tuple(design.block_days(day, blk))
        exact = tuple(day - dt.timedelta(days=k) for k in range(blk[1], blk[0] - 1, -1))
        problems = []
        if days != exact:
            problems.append(f"{p.cube} {day} block {blk}: dates {days[0]} to {days[-1]} "
                            f"({len(days)}), not {exact[0]} to {exact[-1]} ({len(exact)})")
        missing = [d for d in days if d not in ring]
        problems += [f"{p.cube} {day} block {blk}: {d} not read" for d in missing]
        if not missing:
            names = [(name_date(ring[d][2]), name_date(ring[d][3])) for d in days]
            problems += [f"{p.cube} {day} block {blk}: files of {a} and {b} for {d}"
                         for d, (a, b) in zip(days, names) if a != d or b != d]
        if problems:
            raise CheckFailed("R3", problems)
        all_days += days
        sr = np.stack([ring[d][0] for d in days])
        qa = np.stack([ring[d][1] for d in days])
        fa = fully_actual(qa)
        v, m, _ = composite(sr, fa)
        seed = (D.R4_SEED, index, day.toordinal(), i)
        bad = independent_check(sr, qa, v, m, seed)
        if bad:
            raise CheckFailed("R4", [f"{p.cube} {day} block {blk}: {x}" for x in bad])
        used = [d for d, a in zip(days, fa) if a.any()]
        blocks.append({"block": list(blk), "first_day": days[0].isoformat(),
                       "last_day": days[-1].isoformat(), "days": len(days),
                       "dates": [d.isoformat() for d in days],
                       "latest_fully_actual_day": max(used).isoformat() if used else None,
                       "days_with_fully_actual_pixels": len(used),
                       "covered": int(m.sum()), "range": range_counts(sr, fa)})
        values.append(v)
        masks.append(m)
    want = [day - dt.timedelta(days=k) for k in range(design.blocks[-1][1], 0, -1)]
    if sorted(all_days) != want:
        raise CheckFailed("R3", f"{p.cube} {day}: the blocks don't make the days before it")
    masks = np.stack(masks)
    label_sha, label = read_label(labels[(p.cube, day)], design, grid)
    quarters = frame_checks(design, p.cube, day, qa_day[0], masks, label, refs)
    for n in range(len(design.classes)):
        t = label == n
        true[n] += int(t.sum())
        for b in range(len(design.blocks)):
            lost[(b, n)] += int((t & (masks[b] == 0)).sum())
    save_frame(store / f"{p.cube}_{day.isoformat()}.npz",
               {"label_sr": sr_day, "composites": np.concatenate(values), "masks": masks,
                "label": label})
    return {"cube": p.cube, "date": day.isoformat(), "label_sha256": label_sha,
            "blocks": blocks, "quarters": quarters, "label_date_range": range_counts(sr_day)}


def save_frame(path: Path, arrays: dict) -> None:
    """An uncompressed .npz whose entries carry a fixed date, so equal arrays give equal bytes."""
    with zipfile.ZipFile(path, "x", zipfile.ZIP_STORED) as z:
        for name, a in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            with z.open(info, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.ascontiguousarray(a), allow_pickle=False)


def load_frame(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# the run

def git_state(path: Path = D.REPO) -> dict:
    try:
        top = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True)
        if top.returncode != 0:
            return {"commit": None, "clean": None}
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain",
                                "--untracked-files=no"], capture_output=True, text=True,
                               check=True)
        return {"commit": top.stdout.strip(), "clean": dirty.stdout.strip() == ""}
    except FileNotFoundError:
        return {"commit": None, "clean": None}


def untracked(paths, root: Path = D.REPO) -> list:
    """The paths git doesn't track; with clean status, tracked files equal their commit."""
    out = []
    for p in paths:
        r = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", "--",
                            str(Path(p).resolve())], capture_output=True, text=True)
        if r.returncode != 0:
            out.append(Path(p).name)
    return out


def check_commit(state: dict, when: str) -> None:
    if not state.get("commit") or state.get("clean") is not True:
        raise CheckFailed("commit", f"{when}: not a clean git checkout (commit "
                                    f"{state.get('commit')}, clean {state.get('clean')})")


def plan_state() -> dict:
    """The frozen plan and its amendments, where present; a copy without them records that."""
    if not D.PLAN.exists():
        return {"plan": "absent", "amendments": "absent"}
    got = {"plan": sha256(D.PLAN),
           "amendments": sha256(D.AMENDMENTS) if D.AMENDMENTS.exists() else "absent"}
    if got != {"plan": D.PLAN_SHA256, "amendments": D.AMENDMENTS_SHA256}:
        raise CheckFailed("plan", f"the plan or its amendments differ from the frozen ones: {got}")
    return got


def versions() -> dict:
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__}


def relative(path: Path, root: Path) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def coverage_rows(design, lost: dict, true: dict) -> list:
    rows = []
    for b, (a, z) in enumerate(design.blocks):
        for n, c in enumerate(design.classes):
            den, num = true[n], lost[(b, n)]
            rows.append({"block": f"{a}-{z}", "class": c, "n_true": den, "n_not_covered": num,
                         "share_not_covered": repr(num / den) if den else ""})
    return rows


def write_csv(path: Path, rows: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build(design, den_root: Path, store: Path, out: Path, refs_paths: dict = D.REFERENCES,
          git=git_state, log=print, screen: Path = D.SCREEN) -> dict:
    """The build, start to end; raises CheckFailed with nothing written to out or store."""
    t0 = time.time()
    out, store = Path(out), Path(store)
    existing = [n for n in OUTPUTS if (out / n).exists()]
    if existing or store.exists():
        raise CheckFailed("outputs", f"{existing or store} already exists; remove it to rebuild")
    state = git() if git else {"commit": None, "clean": None, "git": "not used"}
    if git:
        check_commit(state, "before the build")
    code = code_hashes(CODE_FILES)
    plan = plan_state()
    planet = Path(den_root) / "planet"
    if len(design.days) != design.n_days or len(design.label_dates) * len(design.places) \
            != design.n_frames:
        raise CheckFailed("R2", "the design's days or frames differ from its counts")
    files = inventory(design, planet)
    grids = headers(design, files)
    labels = label_files(design, planet / "labels")
    refs, ref_hashes = references(design, refs_paths)
    ref_hashes["screen_result"] = screen_check(design, screen)
    totals = reference_totals(design, refs)
    log(f"inputs: {2 * design.n_days * len(design.places)} files, R1 headers and the reference "
        "tables passed")
    tmp_store = store.parent / f".{store.name}.writing-{os.getpid()}"
    tmp_store.mkdir(parents=True)
    tmp = out / f".writing-{os.getpid()}"
    try:
        results = [place_pass(design, i, files, labels, grids[p.cube], refs, tmp_store, log)
                   for i, p in enumerate(design.places)]
        frames = [f for r in results for f in r["frames"]]
        qs = [q for f in frames for q in f["quarters"]]
        got = {"quarters": len(qs), "covered_all": sum(q["covered_all"] for q in qs),
               **{s: sum(q["status"] == s for q in qs) for s, _ in design.statuses}}
        if got != totals:
            raise CheckFailed("R6", f"the frames give {got}, the tables {totals}")
        lost = {k: sum(r["lost"][k] for r in results) for k in results[0]["lost"]}
        true = {k: sum(r["true"][k] for r in results) for k in results[0]["true"]}
        manifest = [(sha256(f), f.name) for f in sorted(tmp_store.iterdir())]
        out.mkdir(parents=True, exist_ok=True)
        tmp.mkdir()
        inputs = [f"{h}  {relative(p, den_root)}" for r in results for h, p in r["hashes"]]
        (tmp / "inputs.sha256").write_text("\n".join(inputs) + "\n")
        (tmp / "composites.sha256").write_text("".join(f"{h}  {n}\n" for h, n in manifest))
        write_csv(tmp / "coverage_by_class.csv", coverage_rows(design, lost, true))
        if git:
            after = git()
            check_commit(after, "before writing")
            if after["commit"] != state["commit"]:
                raise CheckFailed("commit", "the code changed during the build")
        if code_hashes(CODE_FILES) != code:
            raise CheckFailed("commit", "the code files changed during the build")
        refs_now = {k: sha256(p) for k, p in refs_paths.items() if k in ref_hashes}
        refs_now["screen_result"] = sha256(screen)
        if refs_now != ref_hashes:
            raise CheckFailed("R12", "a reference table changed during the build")
        audit = {
            "plan": plan, "code": {**state, "files": code},
            "software": versions(),
            "checks": {c: "passed" for c in ("R1", "R2", "R3", "R4", "R5", "R6", "R7")},
            "references": ref_hashes,
            "totals": got, "grids": {c: {"crs": str(g[0]), "transform": list(g[1])[:6]}
                                     for c, g in grids.items()},
            "inputs_sha256": hashlib.sha256((tmp / "inputs.sha256").read_bytes()).hexdigest(),
            "composites_sha256": hashlib.sha256(
                (tmp / "composites.sha256").read_bytes()).hexdigest(),
            "r4": {"seed": D.R4_SEED, "sample": D.R4_SAMPLE, "per_kind": D.R4_PER_KIND},
            "range_totals": range_totals(frames), "frames": frames,
            "seconds": {**{r["cube"]: r["seconds"] for r in results},
                        "total": round(time.time() - t0, 1)},
        }
        (tmp / "composite_audit.json").write_text(json.dumps(audit, indent=1) + "\n")
        os.replace(tmp_store, store)
        for name in OUTPUTS:
            os.replace(tmp / name, out / name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(tmp_store, ignore_errors=True)
    log(f"every check passed; {len(manifest)} frames in the store")
    return audit


def range_totals(frames: list) -> dict:
    out = {"label_date": {b: {"below": 0, "above": 0} for b in D.BAND_NAMES},
           "history": {b: {"below": 0, "above": 0} for b in D.BAND_NAMES}}
    for f in frames:
        for b in D.BAND_NAMES:
            for side in ("below", "above"):
                out["label_date"][b][side] += f["label_date_range"][b][side]
                out["history"][b][side] += sum(x["range"][b][side] for x in f["blocks"])
    return out


def check_inputs(design, den_root: Path, out: Path, refs_paths: dict = D.REFERENCES,
                 log=print) -> dict:
    """R1 on every file's header and on every PF-QA code, R2 on every label raster, and the
    reference tables' keys and totals. Reads no PF-SR pixel and builds no composite."""
    t0 = time.time()
    report = {"plan": None, "checks": {}}
    try:
        report["plan"] = plan_state()
        planet = Path(den_root) / "planet"
        files = inventory(design, planet)
        grids = headers(design, files)
        report["checks"]["R1"] = "passed (files and headers)"
        for p in design.places:
            for day in design.days:
                path = files[p.cube][day]["PF-QA"]
                _, qa = read_file(path, design, "PF-QA", grids[p.cube], [1, 2, 3])
                bad = code_problems(qa)
                if bad:
                    raise CheckFailed("R1", [f"{p.cube} {path.name}: {x}" for x in bad])
            log(f"{p.cube}: PF-QA codes passed on {len(design.days)} days")
        report["checks"]["R1"] = "passed"
        labels = label_files(design, planet / "labels")
        for (cube, _), path in labels.items():
            read_label(path, design, grids[cube])
        report["checks"]["R2"] = "passed"
        report["references"] = reference_totals(design, references(design, refs_paths)[0])
        screen_check(design, D.SCREEN)
        report["checks"]["reference tables"] = "passed"
        report["files"] = {p.cube: 2 * len(design.days) for p in design.places}
        report["labels"] = len(labels)
        report["result"] = "passed"
    except CheckFailed as e:
        report["result"] = f"{e.check} failed"
        report["problems"] = e.problems[:200]
    report["seconds"] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "input_check.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-inputs", action="store_true",
                    help="R1, R2 and the reference tables only; builds no composite")
    ap.add_argument("--store", type=Path, default=D.STORE)
    ap.add_argument("--without-git", action="store_true",
                    help="for a copy without git: record the code files' SHA-256 only")
    a = ap.parse_args(argv)
    if a.check_inputs:
        report = check_inputs(D.DESIGN, config.DEN_HOME, D.RUNS / "smoke")
        for k, v in report["checks"].items():
            print(f"{k}: {v}")
        print(f"result: {report['result']} ({report['seconds']} s)")
        for x in report.get("problems", [])[:20]:
            print(f"  {x}")
        return 0 if report["result"] == "passed" else 2
    try:
        build(D.DESIGN, config.DEN_HOME, a.store, D.RUNS,
              git=None if a.without_git else git_state)
    except CheckFailed as e:
        print(f"stopped: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
