"""Build Post 4's frames: the map-date image at 3 m and averaged over Sentinel-2's 10 m pixels, the
composite of ten Sentinel-2 bands from the views before the map date, its mask, and the labels.

    python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_build.py
    python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_build.py --check-inputs

The build reads the fetch's stored windows and metadata, the dataset's files and the count's
tables, and nothing over the network. Checks R1 to R9 and the build's part of R14 run as it goes,
each value it writes compared with a second implementation (pixels_or_colors_check.py) at every
pixel. --check-inputs runs R1, R2 and the reference tables' checks, prints pass or fail with
counts, and writes nothing.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import functools
import hashlib
import io
import json
import subprocess
import sys
import time
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pixels_or_colors_check as K  # noqa: E402
import pixels_or_colors_design as D  # noqa: E402
import pixels_or_colors_fetch as F  # noqa: E402

import geoaiwatch  # noqa: E402
from geoaiwatch import labels as L  # noqa: E402

S = F.S
CheckFailed = S.CheckFailed
config = S.config
CODE_FILES = (Path(__file__), Path(K.__file__)) + tuple(F.CODE_FILES) + (
    D.REPO / "src" / "geoaiwatch" / "labels.py",)
OUTPUTS = ("inputs.sha256", "frames.sha256", "build_audit.json", "coverage.csv",
           "classification_by_class.csv", "boundary.csv", "offsets.csv")
QUARTERS = ("NW", "NE", "SW", "SE")
LABEL_CLASSES = D.CLASSES + ("ignored",)


# the code and the plan (R14)

def tracked(path: Path, repo: Path = D.REPO) -> bool:
    """Whether git tracks the file; with clean status, a tracked file equals its commit."""
    r = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", "--",
                        str(Path(path).resolve())], capture_output=True)
    return r.returncode == 0


ABSENT = {"plan.json": "absent", "plan.md": "absent", "amendments.json": "absent",
          "amendment_2.json": "absent"}
AMENDMENT_2 = D.ARTIFACTS / "amendment_2.json"
AMENDMENT_2_SHA256 = "d99cc19fbfc8a1673554d1b43d4a799b7aeba764df46805342f53b2a2e46cda6"


def plan_state(design=D) -> dict:
    """The frozen plan and its two amendments; a copy without all four files, as the public
    repository is, records them as absent."""
    files = (design.PLAN, design.PLAN_MD, design.AMENDMENTS,
             getattr(design, "AMENDMENT_2", AMENDMENT_2))
    if not any(Path(f).exists() for f in files):
        return dict(ABSENT)
    got = {k: S.sha256(f) if Path(f).exists() else "absent" for k, f in zip(ABSENT, files)}
    want = {"plan.json": design.PLAN_SHA256, "plan.md": design.PLAN_MD_SHA256,
            "amendments.json": design.AMENDMENTS_SHA256,
            "amendment_2.json": getattr(design, "AMENDMENT_2_SHA256", AMENDMENT_2_SHA256)}
    bad = [k for k in got if got[k] != want[k]]
    if bad:
        raise CheckFailed("R14", f"{', '.join(bad)} differ from the frozen SHA-256")
    return got


# R1: the dataset's files

def date_of(name: str) -> dt.date | None:
    m = S.DATE_RE.search(Path(name).stem)
    try:
        return dt.date(*map(int, m.groups())) if m else None
    except ValueError:
        return None


def locate(design, den_root: Path) -> dict:
    """(cube, map date) -> {'sr': path, 'label': path}, from the files' own paths; exactly the
    plan's keys, none missing, extra or repeated."""
    planet = Path(den_root) / "planet"
    found, problems = collections.defaultdict(dict), []
    for p in design.PLACES:
        for kind, folder in (("sr", lambda c: config.cube_dir(c, planet) / "PF-SR"),
                             ("label", lambda c: config.label_dir(c, planet / "labels"))):
            try:
                root = folder(p.cube)
            except FileNotFoundError as e:
                problems.append(str(e))
                continue
            seen = collections.Counter()
            files = sorted(root.rglob("*.tif")) if kind == "label" else sorted(root.glob("*.tif"))
            for f in files:
                d = date_of(f.name)
                if kind == "label" and (d is None or d not in design.MAP_DATES):
                    problems.append(f"{f.name}: a label raster outside the plan's map dates")
                    continue
                if d is not None and d in design.MAP_DATES:
                    seen[d] += 1
                    found[(p.cube, d)][kind] = f
            for d in design.MAP_DATES:
                if seen[d] != 1:
                    problems.append(f"{p.cube} {kind} {d}: {seen[d]} files")
    if problems:
        raise CheckFailed("R1", problems)
    return dict(found)


def reference_hashes(raw) -> dict:
    """A manifest's paths and SHA-256, from its bytes (or path); a path listed twice stops."""
    text = raw.decode("utf-8") if isinstance(raw, bytes) else Path(raw).read_text()
    out = {}
    for line in text.splitlines():
        if line.strip():
            sha, rel = line.split(None, 1)
            rel = rel.strip()
            if rel in out:
                raise CheckFailed("R14", f"{rel}: listed twice in a reference manifest")
            out[rel] = sha
    return out


def windows_table(raw: bytes, design) -> dict:
    """The count's windows.csv by key (place, map date, window, quarter): each key once, and
    exactly the keys of the plan's places, the count's map dates, windows and quarters (R7)."""
    out = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        key = (r["cube"], r["map_date"], int(r["window_days"]), r["quarter"])
        if key in out:
            raise CheckFailed("R7", f"{key}: repeated in windows.csv")
        out[key] = r
    want = {(p.cube, md.isoformat(), n, q) for p in design.PLACES for md in S.MAP_DATES
            for n in design.WINDOWS for q in ("all",) + QUARTERS}
    if set(out) != want:
        raise CheckFailed("R7", f"windows.csv: {len(want - set(out))} keys missing, "
                                f"{len(set(out) - want)} extra")
    return out


def table_totals(windows_ref: dict, design) -> tuple:
    """From windows.csv alone, the test quarters covered at every pixel within each window, and
    by fold within 30 days, over the plan's map dates."""
    covered, folds = {n: 0 for n in design.WINDOWS}, {q: 0 for q in QUARTERS}
    days = {md.isoformat() for md in design.MAP_DATES}
    for (cube, md, n, q), r in windows_ref.items():
        if q != "all" and md in days and r["n_clear_strict"] == r["n_pixels"]:
            covered[n] += 1
            folds[q] += n == 30
    return covered, folds


def check_sr(raw: bytes, place, transform: tuple) -> tuple:
    with MemoryFile(raw) as mem, mem.open() as s:
        bad = []
        if s.count != 4 or set(s.dtypes) != {"int16"} or (s.height, s.width) != (1024, 1024):
            bad.append(f"{s.count} bands of {set(s.dtypes)}, {s.height} x {s.width}")
        if (s.crs.to_epsg() if s.crs else None) != place.epsg:
            bad.append(f"CRS {s.crs}")
        if tuple(s.transform)[:6] != tuple(transform):
            bad.append(f"transform {tuple(s.transform)[:6]}")
        return bad, (s.read() if not bad else None)


def check_label(raw: bytes, transform: tuple, epsg: int) -> tuple:
    with MemoryFile(raw) as mem, mem.open() as s:
        bad = []
        if s.count != 7 or set(s.dtypes) != {"uint8"} or (s.height, s.width) != (1024, 1024):
            bad.append(f"{s.count} bands of {set(s.dtypes)}, {s.height} x {s.width}")
        if (s.crs.to_epsg() if s.crs else None) != epsg or tuple(s.transform)[:6] != tuple(
                transform):
            bad.append("a CRS or transform other than the place's")
        if bad:
            return bad, None, None
        arr = s.read()
        if not np.isin(arr, (0, 255)).all():
            return ["values other than 0 and 255"], None, None
        mapped = L.remap_to_retained(L.read_label(mem.name), list(D.CLASSES)).astype(np.int16)
    mapped = np.where(mapped == config.IGNORE_INDEX, K.IGNORE, mapped).astype(np.uint8)
    return [], mapped, arr


def archive_member(names: list, aoi_folder: str, day: dt.date) -> str:
    """The one label raster of a place and map date in labels.zip."""
    prefix = f"labels/{aoi_folder}/Labels/Raster/"
    hits = [n for n in names if n.startswith(prefix) and n.endswith(f"{day.isoformat()}.tif")]
    if len(hits) != 1:
        raise CheckFailed("R1", f"{aoi_folder} {day}: {len(hits)} raster members in the archive")
    return hits[0]


def check_archive(den_root: Path, early: dict, design=D) -> list:
    """R1 for the labels no earlier record hashes: each equals its archive member, byte for byte;
    the archive's SHA-512 is the published one."""
    path = Path(den_root) / design.LABELS_ZIP
    h512, h256 = hashlib.sha512(), hashlib.sha256()
    records = []
    with open(path, "rb") as f:                 # one handle: hashed, then read as the archive
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h512.update(chunk)
            h256.update(chunk)
        if h512.hexdigest() != design.LABELS_ZIP_SHA512:
            raise CheckFailed("R1", f"{design.LABELS_ZIP}'s SHA-512 isn't the published one")
        f.seek(0)
        z = zipfile.ZipFile(f)
        names = z.namelist()
        for (cube, day), (aoi_folder, raw) in sorted(early.items()):
            name = archive_member(names, aoi_folder, day)
            info = z.getinfo(name)
            member = z.read(name)
            same = member == raw
            records.append({"cube": cube, "map_date": day.isoformat(), "member": name,
                            "crc32": f"{info.CRC:08x}", "size": info.file_size,
                            "equal": same})
            if not same:
                raise CheckFailed("R1", f"{cube} {day}: the label differs from {name}")
        z.close()
    return [{**r, "archive_sha256": h256.hexdigest()} for r in records]


# R2: the items and their stored files

FIELDS = ("band", "pixel_m", "source", "path", "band_index", "col_off", "row_off", "width",
          "height", "transform", "crs", "window_sha256", "file_sha256", "offset",
          "quantification", "metadata_path", "metadata_sha256", "product", "baseline",
          "special_values", "metadata_source")


def load_bands(runs: Path, store: Path, kept: dict, grids: dict, fa_raw: bytes,
               design=D) -> tuple:
    """bands.csv, bound to the fetch's audit; per kept item, one 'unread' row with the plan's
    reason or ten band rows of a fresh read, each recorded field equal to what the stored files'
    bytes give, read once and kept for the check module; returns per item its arrays,
    transforms, metadata and bytes, and bands.csv's SHA-256."""
    raw = (runs / "bands.csv").read_bytes()
    fa = json.loads(fa_raw)
    if S.sha256_bytes(raw) != fa.get("bands_csv_sha256") or fa.get("failures") != 0:
        raise CheckFailed("R2", "bands.csv differs from fetch_audit.json, or the fetch failed")
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    by_item = collections.defaultdict(list)
    for r in rows:
        by_item[(r["cube"], r["item_id"])].append(r)
    wanted = {(cube, it["item_id"]) for cube, items in kept.items() for it in items}
    out, problems = {}, []
    if set(by_item) != wanted:
        problems.append(f"bands.csv's items aren't the kept items: "
                        f"{sorted(set(by_item) ^ wanted)[:5]}")
    for cube, items in kept.items():
        for it in items:
            got = by_item.get((cube, it["item_id"]), [])
            status = [r["status"] for r in got]
            if status == ["unread"]:
                if got[0]["reason"] != F.UNREAD:
                    problems.append(f"{it['item_id']}: unread for {got[0]['reason']!r}")
                out[it["item_id"]] = None
                continue
            if set(status) - {"read", "verified"} or [r["band"] for r in got] != list(D.BANDS):
                problems.append(f"{it['item_id']}: {status} with bands "
                                f"{[r['band'] for r in got]}")
                continue
            files = F.item_files(it)
            root = F.safe_root(it["href"], it["item_id"])
            raws = {k: (store / files[k]).read_bytes() for k in ("10m", "20m", "xml")}
            try:
                sources = F.band_sources(F.bound_metadata(raws["xml"], it), it, root)
                again = F.check_stored(it, grids[cube], store, files, sources, raws["xml"],
                                       raws=raws)
            except (ValueError, KeyError) as e:
                problems.append(f"{it['item_id']}: {e}")
                continue
            meta_src = f"{root}/MTD_MSIL2A.xml"
            mine = [{k: str({**r, "metadata_source": meta_src}[k]) for k in FIELDS}
                    for r in again]
            if mine != [{k: r[k] for k in FIELDS} for r in got]:
                problems.append(f"{it['item_id']}: the stored files differ from bands.csv")
                continue
            arrays, grid_of = {}, {}
            for size, names in (("10m", D.BANDS_10), ("20m", D.BANDS_20)):
                for b, band in zip(names, F.stored_bands(raws[size])):
                    arrays[b] = band["array"]
                    grid_of[b] = (band["transform"], band["shape"])
            out[it["item_id"]] = {"arrays": arrays, "grids": grid_of, "meta": raws["xml"],
                                  "raw": {"10m": raws["10m"], "20m": raws["20m"]},
                                  "offsets": {r["band"]: float(r["offset"]) for r in got},
                                  "quant": float(got[0]["quantification"])}
    if problems:
        raise CheckFailed("R2", problems)
    return out, S.sha256_bytes(raw)


def load_scl(store: Path, row: dict) -> tuple:
    try:
        raw = (store / row["path"]).read_bytes()
    except FileNotFoundError:
        raise CheckFailed("R2", f"{row['path']}: absent from the store")
    if S.sha256_bytes(raw) != row["sha256"]:
        raise CheckFailed("R2", f"{row['path']}: SHA-256 differs from items.csv")
    with MemoryFile(raw) as mem, mem.open() as s:
        return s.read(1), s.transform, raw


# the frame's values

def gather(arr: np.ndarray, idx: tuple) -> np.ndarray:
    rr, cc, inside = idx
    if not inside.all():
        raise CheckFailed("R2", f"{int((~inside).sum())} Fusion centres outside a window")
    return arr[rr, cc]


def median_views(values: np.ndarray, views: np.ndarray) -> np.ndarray:
    """Per pixel, the median of values over the items where views is true, the mean of the middle
    two for an even number, float64; NaN-sorted; 0 where no view."""
    k = views.sum(axis=0)
    s = np.sort(np.where(views, values, np.nan), axis=0)
    i = np.maximum((k - 1) // 2, 0)
    j = np.maximum(k // 2, 0)
    lo = np.take_along_axis(s, i[None], 0)[0]
    hi = np.take_along_axis(s, j[None], 0)[0]
    return np.where(k > 0, (lo + hi) / 2, 0.0)


def boundary_sat(label: np.ndarray, half: int = 3) -> tuple:
    """Boundary flags by summed-area tables (1 boundary, 0 interior, IGNORE elsewhere), and, per
    pixel, whether its square holds an ignored pixel."""
    h, w = label.shape
    r0 = np.clip(np.arange(h) - half, 0, h)
    r1 = np.clip(np.arange(h) + half + 1, 0, h)
    c0 = np.clip(np.arange(w) - half, 0, w)
    c1 = np.clip(np.arange(w) + half + 1, 0, w)

    def window_sum(m):
        sat = np.zeros((h + 1, w + 1), np.int64)
        sat[1:, 1:] = m.astype(np.int64).cumsum(0).cumsum(1)
        return (sat[np.ix_(r1, c1)] - sat[np.ix_(r0, c1)] - sat[np.ix_(r1, c0)]
                + sat[np.ix_(r0, c0)])

    present = np.stack([window_sum(label == k) > 0 for k in range(len(D.CLASSES))])
    kept = label != K.IGNORE
    n_classes = present.sum(axis=0)
    flags = np.full((h, w), K.IGNORE, np.uint8)
    flags[kept] = (n_classes[kept] > 1).astype(np.uint8)
    return flags, window_sum(label == K.IGNORE) > 0


def averaged_bincount(codes: np.ndarray, idx: tuple, shape: tuple) -> tuple:
    rr, cc, inside = idx
    if not inside.all():
        raise CheckFailed("R6", "a Fusion centre outside the 10 m lattice")
    flat = (rr * shape[1] + cc).ravel()
    n = np.bincount(flat, minlength=shape[0] * shape[1])
    out = np.empty(codes.shape, np.float32)
    for k in range(codes.shape[0]):
        sums = np.bincount(flat, weights=codes[k].ravel().astype(np.float64),
                           minlength=shape[0] * shape[1])
        with np.errstate(invalid="ignore"):          # cells with no Fusion centre aren't read
            mean = sums / (n * 10_000.0)
        out[k] = mean[flat].reshape(codes.shape[1:]).astype(np.float32)
    return out, n.reshape(shape)


def edge_flags(origin: float, step: float, n: int, cell_origin: float, cell: int) -> np.ndarray:
    """Which of n Fusion columns or rows have their centres on an edge of a grid of pixel size
    cell, with the transforms' values in whole millimetres, as containing() reads them."""
    o, s, co = (Fraction(S.millimetres(v), 1000) for v in (origin, step, cell_origin))
    return np.array([((o + (2 * i + 1) * s / 2 - co) / cell).denominator == 1 for i in range(n)])


def lattice(grid) -> tuple:
    """Sentinel-2's 10 m lattice over the frame: edges on whole multiples of 10 m."""
    c0, r0, w, h = F.exact_window(grid.transform, grid.width, grid.height,
                                  Affine(10, 0, 0, 0, -10, 0), 10)
    return Affine(10, 0, 10 * c0, 0, -10, -10 * r0), (h, w)


# the offset (descriptive)

def hann2(shape: tuple) -> np.ndarray:
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1]))


def upsampled_dft(data: np.ndarray, size: int, factor: int, offsets: tuple) -> np.ndarray:
    """The inverse DFT of data on a grid upsampled by factor, size samples from offsets."""
    rows, cols = data.shape
    kc = np.exp((-2j * np.pi / (cols * factor)) * np.outer(
        np.fft.ifftshift(np.arange(cols)) - cols // 2, np.arange(size) - offsets[1]))
    kr = np.exp((-2j * np.pi / (rows * factor)) * np.outer(
        np.arange(size) - offsets[0], np.fft.ifftshift(np.arange(rows)) - rows // 2))
    return kr @ data @ kc


def phase_correlation(moving: np.ndarray, ref: np.ndarray, factor: int = 100) -> dict:
    """The shift (rows, columns) of moving relative to ref, by phase correlation with a Hann
    window, refined by an upsampled DFT over 1.5 pixels; undefined on a tied integer peak."""
    a = (moving - moving.mean()) * hann2(moving.shape)
    b = (ref - ref.mean()) * hann2(ref.shape)
    prod = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    mag = np.abs(prod)
    prod = np.where(mag > 0, prod / np.where(mag > 0, mag, 1), 0)
    cc = np.abs(np.fft.ifft2(prod))
    top = cc.max()
    peaks = np.argwhere(cc == top)
    if len(peaks) != 1 or top == 0:
        return {"undefined": "a tied integer peak"}
    shift = peaks[0].astype(float)
    n = np.array(cc.shape)
    shift = np.where(shift > n // 2, shift - n, shift)
    size = int(np.ceil(1.5 * factor))
    centre = size // 2
    offs = (centre - shift[0] * factor, centre - shift[1] * factor)
    up = np.abs(upsampled_dft(np.conj(prod), size, factor, offs)) / cc.size
    best = np.argwhere(up == up.max())
    pick = min(best, key=lambda p: float(((p - centre) ** 2).sum()))
    refined = shift + (pick - centre) / factor
    return {"rows": float(refined[0]), "cols": float(refined[1]), "peak": float(up.max())}


# one frame

def classification_status(store: Path, kept: dict, grids: dict, bands: dict,
                          design=D) -> dict:
    """R2 before any frame, the input check included: every kept item's classification window,
    read once and bound to items.csv's SHA-256, decoded by the check module on Fusion's grid; an
    item is read exactly when that window gives a Fusion pixel a strict-clear class, the fetch's
    rule (bands.csv's "unread" means none). Returns each place's windows, (array, transform,
    bytes) by item, for the frames."""
    out, bad = {}, []
    for p in design.PLACES:
        g = grids[p.cube]
        a, _, c, _, e, f = g.transform
        fusion = (c, f, a, g.height, g.width)
        out[p.cube] = {r["item_id"]: load_scl(store, r) for r in kept[p.cube]}
        for iid, (_, _, raw) in out[p.cube].items():
            clear = K.strict_pixels(raw, fusion) > 0
            if clear and bands[iid] is None:
                bad.append(f"{iid}: unread, but strict clear at a Fusion pixel")
            elif not clear and bands[iid] is not None:
                bad.append(f"{iid}: read, but strict clear at no Fusion pixel")
    if bad:
        raise CheckFailed("R2", bad)
    return out


def frame_values(fr: dict, design=D) -> dict:
    """The composite, mask, windows, views, averaged image and flags of one frame, with the
    second implementations' comparisons. fr holds the frame's inputs."""
    grid, md = fr["grid"], fr["map_date"]
    items = fr["items90"]
    ages = np.array([(md - dt.date.fromisoformat(r["day"])).days for r in items])
    cache = fr["cache"]
    strict = np.stack([np.isin(S.classes_on_grid(*fr["scl"][r["item_id"]], grid, cache)[0],
                               D.STRICT) for r in items]) if items else np.zeros(
        (0, grid.height, grid.width), bool)
    counts = {n: strict[ages <= n].sum(axis=0).astype(np.int32) for n in D.WINDOWS}
    window = np.zeros((grid.height, grid.width), np.uint8)
    for n in reversed(D.WINDOWS):
        window = np.where(counts[n] > 0, n, window)
    limit = np.where(window > 0, window.astype(np.int16), -1)
    views = strict & (ages[:, None, None] <= limit[None])
    nviews = views.sum(axis=0).astype(np.uint8)
    mask = (window > 0).astype(np.uint8)
    used = [i for i, r in enumerate(items) if views[i].any()]
    if any(fr["bands"][items[i]["item_id"]] is None for i in used):
        raise CheckFailed("R2", "a view from an item the fetch didn't read")
    comp = np.zeros((len(D.BANDS), grid.height, grid.width), np.float32)
    dn_at, ranges, nodata = {}, {}, {}
    for k, b in enumerate(D.BANDS):
        if not used:
            continue
        dn = np.stack([gather(fr["bands"][items[i]["item_id"]]["arrays"][b],
                              fr["index"](fr["bands"][items[i]["item_id"]]["grids"][b]))
                       for i in used])
        v = views[used]
        bad = v & (dn > D.DN_VALID[1])
        if bad.any():
            raise CheckFailed("R5", f"{fr['key']} {b}: {int(bad.sum())} views with a DN above "
                                    f"32,767")
        vb = v & (dn >= D.DN_VALID[0])          # amendment 2: DN 0 is no data for this band
        off = np.array([fr["bands"][items[i]["item_id"]]["offsets"][b] for i in used])
        q = np.array([fr["bands"][items[i]["item_id"]]["quant"] for i in used])
        refl = (dn.astype(np.float64) + off[:, None, None]) / q[:, None, None]
        if not np.isfinite(refl[vb]).all():
            raise CheckFailed("R5", f"{fr['key']} {b}: a converted value isn't finite")
        comp[k] = median_views(refl, vb).astype(np.float32)
        ranges[b] = (int((vb & (refl < 0)).sum()), int((vb & (refl > 1)).sum()), int(vb.sum()))
        nodata[b] = (int((v & ~vb).sum()), int(((v.sum(axis=0) > 0) & (vb.sum(axis=0) == 0)).sum()))
        dn_at[b] = (dn, used)
    avg, cells = averaged_bincount(fr["sr"], fr["lattice_index"], fr["lattice_shape"])
    flags, ignored_near = boundary_sat(fr["label"])
    return {"counts": counts, "window": window, "views": views, "nviews": nviews, "mask": mask,
            "comp": comp, "avg": avg, "cells": cells, "flags": flags, "strict": strict,
            "ignored_near": ignored_near, "used": [items[i]["item_id"] for i in used],
            "latest": max((items[i]["day"] for i in used), default=None), "ranges": ranges,
            "nodata": nodata,
            "dn_at": dn_at, "ages": ages}


def second_implementation(fr: dict, v: dict) -> dict:
    """R5, R6 and R9 at every value of the frame, the check module reading the stored files'
    bytes itself: its composite, views, windows, mask and the items used, compared whether or not
    any item was read; every native grid's placement as the primary consumed it from its caches
    (a band grid no view used is computed here), against the exact oracle, at every row and
    column; the averaged image; and the boundary flags from its own decode of the label."""
    grid, key = fr["grid"], fr["key"]
    a, _, c, _, e, f = grid.transform
    read = {iid: b for iid, b in fr["bands"].items() if b is not None}
    kr = K.frame_check(fr["kept_k"], fr["map_date"].isoformat(),
                       (c, f, a, grid.height, grid.width), fr["scl_raw"],
                       {iid: b["raw"] for iid, b in read.items()},
                       {iid: b["meta"] for iid, b in read.items()}, D.BANDS, D.PIXEL_M)
    if kr["problems"]:
        raise CheckFailed("R5", [f"{key}: {x}" for x in kr["problems"]])
    if kr["ids90"] != [r["item_id"] for r in fr["items90"]]:
        raise CheckFailed("R3", f"{key}: the 90-day items differ from the check's")
    grids = {}
    for r in fr["items90"]:
        arr, t_ = fr["scl"][r["item_id"]]
        grids[("scl", t_.c, t_.f)] = (t_, arr.shape)
        if r["item_id"] in read:
            for b in D.BANDS:
                g = read[r["item_id"]]["grids"][b]
                grids[(b, g[0].c, g[0].f)] = g
    for gkey, (t_, shape) in grids.items():
        consumed = (fr["cache"] if gkey[0] == "scl" else fr["index_cache"]).get(
            (tuple(t_)[:6], shape))
        if consumed is None and gkey[0] == "scl":
            raise CheckFailed("R6", f"{key}: no placement recorded for a classification window")
        rr, cc, inside = consumed if consumed is not None else S.containing(grid, t_, shape)
        if gkey not in kr["indices"]:
            raise CheckFailed("R6", f"{key}: the check placed no {gkey[0]} grid at {gkey[1:]}")
        rows, cols = kr["indices"][gkey]
        if not inside.all() or not np.array_equal(rr, np.broadcast_to(rows[:, None], rr.shape)) \
                or not np.array_equal(cc, np.broadcast_to(cols[None, :], cc.shape)):
            raise CheckFailed("R6", f"{key}: the {gkey[0]} indices differ from the oracle's")
    for name, mine, theirs in (("composite", v["comp"], kr["comp"]),
                               ("views", v["nviews"], kr["nviews"]),
                               ("windows", v["window"], kr["window"]),
                               ("mask", v["mask"], kr["mask"])):
        if mine.shape != theirs.shape or not np.array_equal(mine, theirs):
            raise CheckFailed("R5", f"{key}: the {name} differs from the second implementation")
    if v["used"] != kr["used"]:
        raise CheckFailed("R5", f"{key}: the items used differ from the check's")
    lt, (lh, lw) = fr["lattice"]
    rows = K.oracle_indices(f, e, grid.height, lt.f, -lt.e, "y")
    cols = K.oracle_indices(c, a, grid.width, lt.c, lt.a, "x")
    rr, cc, _ = fr["lattice_index"]
    if not (np.array_equal(rr, np.broadcast_to(rows[:, None], rr.shape))
            and np.array_equal(cc, np.broadcast_to(cols[None, :], cc.shape))):
        raise CheckFailed("R6", f"{key}: the 10 m indices differ from the oracle's")
    want, n = K.averaged(fr["sr"], rows, cols, (lh, lw))
    if not np.array_equal(want, v["avg"]) or not np.array_equal(n, v["cells"]):
        raise CheckFailed("R6", f"{key}: averaged values differ from the second "
                                "implementation")
    flags = K.boundary_flags(fr["label_k"])
    if not np.array_equal(flags, v["flags"]):
        raise CheckFailed("R9", f"{key}: boundary flags differ from the second implementation")
    return {"items": kr["items"], "flags": flags}


def r4_sample(fr: dict, v: dict, position: int, design=D, items_k=None) -> dict:
    """R4's audit at sampled pixels: from the check module's own reads of the stored windows,
    each window's ordered strict-clear item IDs, the window, the views, their number and DNs and
    the mask, against the build's."""
    h, w = v["window"].shape
    rng = np.random.default_rng(position)
    chosen = list(rng.choice(h * w, design.R4_SAMPLE, replace=False))
    taken = set(chosen)
    n = v["nviews"].ravel()
    win = v["window"].ravel()
    edge = fr["edge_masks"]
    strata = {"window_30": win == 30, "window_60": win == 60, "window_90": win == 90,
              "window_none": win == 0, "one_view": n == 1, "odd_views": (n > 1) & (n % 2 == 1),
              "even_views": (n > 0) & (n % 2 == 0), "edge_10m": edge[10].ravel(),
              "edge_20m": edge[20].ravel()}
    absent, exhausted = [], []
    for name, m in strata.items():
        cand = np.array(sorted(set(np.flatnonzero(m)) - taken))
        if len(cand) == 0:
            (exhausted if m.any() else absent).append(name)
            continue
        pick = rng.choice(cand, min(design.R4_PER_STRATUM, len(cand)), replace=False)
        chosen += list(pick)
        taken |= set(pick)
    a, _, c, _, _, f = fr["grid"].transform
    ids90 = [r["item_id"] for r in fr["items90"]]
    bad = []
    for flat in chosen:
        i, j = divmod(int(flat), w)
        got = K.audit_pixel((c, f, a), i, j, items_k)
        clear = v["strict"][:, i, j] if len(ids90) else np.zeros(0, bool)
        by_window = {nw: [ids90[k] for k in np.flatnonzero(clear & (v["ages"] <= nw))]
                     for nw in design.WINDOWS}
        ids = [ids90[k] for k in np.flatnonzero(v["views"][:, i, j])] if len(ids90) else []
        mine = {"window": int(v["window"][i, j]), "ids": ids, "n": int(v["nviews"][i, j]),
                "by_window": by_window, "mask": int(v["mask"][i, j]),
                "dn": {b: [int(v["dn_at"][b][0][v["dn_at"][b][1].index(k), i, j])
                           for k in np.flatnonzero(v["views"][:, i, j])] for b in D.BANDS}
                if ids else {}}
        theirs = {"window": got["window"], "ids": got["ids"], "n": got["n"],
                  "by_window": got["by_window"], "mask": int(got["window"] > 0),
                  "dn": got["dn"] if got["ids"] else {}}
        if mine != theirs:
            bad.append(f"pixel {i},{j}")
    if bad:
        raise CheckFailed("R4", f"{fr['key']}: the audit differs at {len(bad)} pixels: "
                                f"{', '.join(bad[:5])}")
    return {"pixels": len(chosen), "absent": absent, "exhausted": exhausted}


# the build

def save_frame(path: Path, arrays: dict) -> bytes:
    return S.save_counts(path, arrays)


def quarter_slices():
    return {q: (slice(r, r + config.HALF), slice(c, c + config.HALF))
            for q, (r, c) in config.QUADS.items()}


def compare_halves(a, b) -> int:
    """Larger boundary share first, compared by cross-multiplying, then place, then date."""
    x = a["boundary"] * b["labelled"] - b["boundary"] * a["labelled"]
    if x:
        return -1 if x > 0 else 1
    return -1 if (a["place"], a["date"]) < (b["place"], b["date"]) else 1


def near_infrared_support(raw: bytes) -> dict:
    out = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        key = (config.strip_zone(r["cube"]), r["date"][:10], r["fold"])
        values = [float(r[f"sup_{c}"]) for c in D.CLASSES]
        if any(v != int(v) for v in values):
            raise CheckFailed("R8", f"{key}: a support that isn't a whole number")
        sup = tuple(int(v) for v in values)
        if out.setdefault(key, sup) != sup:
            raise CheckFailed("R8", f"{key}: support differs between rows")
    return out


def boundary_problems(raw: bytes, kcounts: dict, design) -> None:
    """R9 on boundary.csv as written: by key, each quarter's boundary and interior pixels by
    class, its share, rank and half equal those of the check module's own counts and sort; each
    key once, the plan's quarters exactly, and 48 a half in each fold of 96."""
    rows = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        key = (r["cube"], r["map_date"], r["quarter"])
        if key in rows:
            raise CheckFailed("R9", f"{key}: repeated in boundary.csv")
        rows[key] = r
    want = {(c, d, q) for (c, d) in kcounts for q in QUARTERS}
    if set(rows) != want:
        raise CheckFailed("R9", f"boundary.csv's keys differ: {sorted(set(rows) ^ want)[:5]}")
    places = [p.cube for p in design.PLACES]
    bad = []
    for q in QUARTERS:
        stats = [(places.index(c), d, sum(kcounts[(c, d)][q][0]),
                  sum(kcounts[(c, d)][q][0]) + sum(kcounts[(c, d)][q][1]), (c, d))
                 for (c, d) in kcounts]
        order = K.halves(stats)
        for rank, (c, d) in enumerate(order, start=1):
            bnd, inr = kcounts[(c, d)][q]
            want_row = {**{f"boundary_{n}": str(v) for n, v in zip(D.CLASSES, bnd)},
                        **{f"interior_{n}": str(v) for n, v in zip(D.CLASSES, inr)},
                        "share": f"{sum(bnd)}/{sum(bnd) + sum(inr)}", "rank": str(rank),
                        "half": "more" if rank <= len(order) // 2 else "other"}
            got = {k: rows[(c, d, q)][k] for k in want_row}
            if got != want_row:
                bad.append(f"{c} {d} {q}: {got} against the check's {want_row}")
        halves = collections.Counter(rows[(c, d, q)]["half"] for (c, d) in kcounts)
        if len(kcounts) % 2 == 0 and halves != {"more": len(kcounts) // 2,
                                                 "other": len(kcounts) // 2}:
            bad.append(f"fold {q}: halves {dict(halves)}")
    if bad:
        raise CheckFailed("R9", bad[:20])


def build(design=D, den_root: Path = config.DEN_HOME, store: Path = D.STORE,
          runs: Path = D.RUNS, git=S.git_state, check_inputs: bool = False,
          require_plan: bool = True, log=print) -> dict:
    """A counted build needs the plan and git; a reproduction runs only from a copy without the
    plan, and records that."""
    t0 = time.time()
    store, runs = Path(store), Path(runs)
    state = git() if git else {"commit": None, "clean": None, "git": "not used"}
    if git:
        S.check_commit(state, "before the build")
    S.check_imported((geoaiwatch, config, L))
    code = {S.relative(f, D.REPO): S.sha256(f) for f in CODE_FILES}
    plan = plan_state(design)
    if require_plan and plan == ABSENT:
        raise CheckFailed("R14", "the plan is absent; a reproduction runs with --without-plan")
    if not require_plan and plan != ABSENT:
        raise CheckFailed("R14", "a reproduction runs from a copy without the plan, and this "
                                 "copy has it")
    if require_plan and not check_inputs and not git:
        raise CheckFailed("R14", "a counted build needs git")
    fa_raw = (runs / "fetch_audit.json").read_bytes()
    # the reference tables: each read once, hashed and parsed from the same bytes
    refs_raw = {k: Path(p).read_bytes() for k, p in design.REFERENCES.items()}
    refs = {k: S.sha256_bytes(b) for k, b in refs_raw.items()}
    digest, fetch_audit, kept = F.load_items(design.AVAILABILITY, design, {
        "items.csv": refs_raw["items"], "fetch_audit.json": refs_raw["fetch_audit"],
        "count_audit.json": refs_raw["count_audit"]})
    ca = json.loads(refs_raw["count_audit"])
    if ca.get("windows_csv_sha256") != refs["windows"] or \
            ca.get("counts_sha256_sha256") != refs["counts"]:
        raise CheckFailed("R14", "the count's audit names another windows.csv or counts.sha256")
    screen = json.loads(refs_raw["screen"])
    if screen.get("retained_classes") != list(design.CLASSES) or \
            not {p.aoi for p in design.PLACES} <= set(screen.get("eligible_aois") or []):
        raise CheckFailed("R1", "screen_result.json's classes or places aren't the plan's")
    kept_k = {}
    for p in design.PLACES:
        mine = K.kept_items(refs_raw["items"], p.cube, p.epsg, S.FIRST_DAY.isoformat(),
                            S.LAST_DAY.isoformat())
        if [iid for *_, iid in mine] != [r["item_id"] for r in kept[p.cube]]:
            raise CheckFailed("R2", f"{p.cube}: the kept items differ from the check's selection")
        kept_k[p.cube] = mine
    grids = {}
    for p in design.PLACES:
        g = S.fusion_grid(S.Place(p.cube, p.name, p.epsg), den_root)
        if fetch_audit["grids"].get(p.cube) != json.loads(json.dumps(g.record())):
            raise CheckFailed("R1", f"{p.cube}: the Fusion grid differs from the count's")
        grids[p.cube] = g
    # R1
    files = locate(design, den_root)
    real = reference_hashes(refs_raw["real_days_inputs"])
    inputs, problems, raws, early = [], [], {}, {}
    sr_range = np.zeros((4, 2), np.int64)
    for p in design.PLACES:
        for md in design.MAP_DATES:
            fs = files[(p.cube, md)]
            for kind in ("sr", "label"):
                raw = fs[kind].read_bytes()
                rel = S.relative(fs[kind], den_root)
                sha = S.sha256_bytes(raw)
                inputs.append((sha, rel))
                if kind == "sr" or md >= design.FIRST_REAL_DAYS_LABEL:
                    if real.get(rel) != sha:
                        problems.append(f"{rel}: SHA-256 differs from the real-days post's")
                else:
                    folder = fs[kind].relative_to(Path(den_root) / "planet" / "labels").parts[0]
                    if folder != p.aoi:
                        problems.append(f"{rel}: in {folder}, not the place's {p.aoi}")
                    early[(p.cube, md)] = (p.aoi, raw)
                raws[(p.cube, md, kind)] = raw
    if problems:
        raise CheckFailed("R1", problems)
    archive = check_archive(den_root, early, design)
    labels, labels_k, decoded_bad = {}, {}, []
    for p in design.PLACES:
        for md in design.MAP_DATES:
            bad, sr = check_sr(raws[(p.cube, md, "sr")], p, grids[p.cube].transform)
            bad2, lab, raw7 = check_label(raws[(p.cube, md, "label")], grids[p.cube].transform,
                                          p.epsg)
            if bad or bad2:
                problems += [f"{p.cube} {md}: {x}" for x in bad + bad2]
                continue
            labels_k[(p.cube, md)] = K.decode_label(raw7)
            if not np.array_equal(lab, labels_k[(p.cube, md)]):
                decoded_bad.append(f"{p.cube} {md}")
            labels[(p.cube, md)] = lab
            if not check_inputs:
                sr_range[:, 0] += (sr < D.SR_VALID[0]).reshape(4, -1).sum(axis=1)
                sr_range[:, 1] += (sr > D.SR_VALID[1]).reshape(4, -1).sum(axis=1)
    if problems or decoded_bad:
        raise CheckFailed("R1", problems + [f"{k}: the label's decode differs" for k in
                                            decoded_bad])
    # R2
    bands, bands_sha = load_bands(runs, store, kept, grids, fa_raw, design)
    scl_loaded = classification_status(store, kept, grids, bands, design)
    # R7, R8 references
    windows_ref = windows_table(refs_raw["windows"], design)
    covered_t, folds_t = table_totals(windows_ref, design)
    if covered_t != design.COVERED_ALL or folds_t != design.COVERED_30_FOLDS:
        raise CheckFailed("R7", f"windows.csv gives {covered_t} quarters covered and {folds_t} "
                                f"by fold within 30 days")
    support = near_infrared_support(refs_raw["near_infrared_cells"])
    counts_sums = reference_hashes(refs_raw["counts"])
    for (cube, md), lab in labels.items():
        for q, (rs, cs) in quarter_slices().items():
            sup = tuple(int((lab[rs, cs] == k).sum()) for k in range(len(D.CLASSES)))
            if min(sup) < design.MIN_SUPPORT or support.get((cube, md.isoformat(), q)) != sup:
                raise CheckFailed("R8", f"{cube} {md} {q}: support {sup}, the near-infrared "
                                        f"post's {support.get((cube, md.isoformat(), q))}")
    if check_inputs:
        out = {"R1": "pass", "R2": "pass", "R7 table": "pass", "R8": "pass",
               "frames": len(labels), "inputs": len(inputs), "early_labels": len(archive),
               "items_read": sum(b is not None for b in bands.values()),
               "windows_rows": len(windows_ref), "support_keys": len(support)}
        log(json.dumps(out))
        return out
    # per frame
    runs.mkdir(parents=True, exist_ok=True)
    frame_hashes, frames_log, coverage, quarters = [], {}, [], []
    clsbycls = collections.defaultdict(lambda: np.zeros((len(LABEL_CLASSES), 12), np.int64))
    s2_range = collections.defaultdict(lambda: np.zeros(3, np.int64))
    s2_nodata = collections.defaultdict(lambda: np.zeros(2, np.int64))
    offsets, r4_log, edges, cells_by_n, counts_files, kcounts = [], {}, {}, {}, {}, {}
    position = 0
    for pi, p in enumerate(design.PLACES):
        grid = grids[p.cube]
        cache = {}
        counts_raw = (store / "counts" / f"{p.cube}.npz").read_bytes()
        counts_files[p.cube] = S.sha256_bytes(counts_raw)
        if counts_sums.get(f"counts/{p.cube}.npz") != counts_files[p.cube]:
            raise CheckFailed("R4", f"{p.cube}.npz: SHA-256 differs from counts.sha256")
        with np.load(io.BytesIO(counts_raw), allow_pickle=False) as z:
            pixel_counts = {k: z[k] for k in z.files}
        loaded = scl_loaded[p.cube]
        scl = {k: v[:2] for k, v in loaded.items()}
        scl_raw = {k: v[2] for k, v in loaded.items()}
        lt, lshape = lattice(grid)
        lidx = S.containing(grid, lt, lshape)
        a, _, c, _, e, f = grid.transform
        any_read = next(it for it in kept[p.cube] if bands[it["item_id"]] is not None)
        t20 = scl[any_read["item_id"]][1]
        col10 = edge_flags(c, a, grid.width, lt.c, 10)
        row10 = edge_flags(f, e, grid.height, lt.f, 10)
        col20 = edge_flags(c, a, grid.width, t20.c, 20)
        row20 = edge_flags(f, e, grid.height, t20.f, 20)
        edges[p.cube] = ((int(col10.sum()), int(row10.sum())), (int(col20.sum()),
                                                                int(row20.sum())))
        want_edges = design.EDGES.get(p.cube)
        oracle = ((K.on_edges(c, a, grid.width, lt.c, 10), K.on_edges(f, e, grid.height, lt.f,
                                                                       10)),
                  (K.on_edges(c, a, grid.width, t20.c, 20), K.on_edges(f, e, grid.height, t20.f,
                                                                        20)))
        if edges[p.cube] != oracle or (want_edges and tuple(map(tuple, want_edges)) !=
                                       edges[p.cube]):
            raise CheckFailed("R6", f"{p.cube}: edge columns and rows {edges[p.cube]}, "
                                    f"the plan's {want_edges}, the oracle's {oracle}")
        edge_masks = {10: np.logical_or.outer(row10, col10),
                      20: np.logical_or.outer(row20, col20)}
        cells_by_n[p.cube] = None
        idx_cache = {}

        def index(g, grid=grid, idx_cache=idx_cache):
            key = (tuple(g[0])[:6], g[1])
            if key not in idx_cache:
                idx_cache[key] = S.containing(grid, g[0], g[1])
            return idx_cache[key]

        for md in design.MAP_DATES:
            key = f"{p.cube} {md}"
            lists = {}
            rows3 = [(r["day"], r["platform"], r["item_id"]) for r in kept[p.cube]]
            for n in D.WINDOWS:
                lo = md - dt.timedelta(days=n)
                mine = [r for r in kept[p.cube]
                        if lo <= dt.date.fromisoformat(r["day"]) < md]
                lists[n] = mine
                if [r["item_id"] for r in mine] != K.window_items(rows3, md.isoformat(), n):
                    raise CheckFailed("R3", f"{key} {n} days: the list differs from the check's")
                ref = windows_ref.get((p.cube, md.isoformat(), n, "all"))
                if ref is None or int(ref["acquisitions"]) != len(mine):
                    raise CheckFailed("R3", f"{key} {n} days: {len(mine)} acquisitions, "
                                            f"windows.csv {ref and ref['acquisitions']}")
            if not ({r["item_id"] for r in lists[30]} <= {r["item_id"] for r in lists[60]}
                    <= {r["item_id"] for r in lists[90]}):
                raise CheckFailed("R3", f"{key}: the windows aren't nested")
            with MemoryFile(raws[(p.cube, md, "sr")]) as mem, mem.open() as s:
                sr = s.read()
            fr = {"key": key, "grid": grid, "map_date": md, "items90": lists[90],
                  "kept_k": kept_k[p.cube], "scl_raw": scl_raw,
                  "label_k": labels_k[(p.cube, md)],
                  "cache": cache, "scl": scl, "bands": bands, "index": index,
                  "index_cache": idx_cache, "sr": sr,
                  "label": labels[(p.cube, md)], "lattice": (lt, lshape),
                  "lattice_index": lidx, "lattice_shape": lshape, "edge_masks": edge_masks}
            v = frame_values(fr, design)
            # R4: counts at every pixel
            for n in D.WINDOWS:
                if not np.array_equal(v["counts"][n], pixel_counts[f"{md}_{n}_strict"]):
                    raise CheckFailed("R4", f"{key} {n} days: counts differ from the count's")
            if not set(v["used"]) <= {r["item_id"] for r in lists[90]}:
                raise CheckFailed("R3", f"{key}: an item used outside the 90 days")
            second = second_implementation(fr, v)
            kcounts[(p.cube, md.isoformat())] = K.quarter_counts(fr["label_k"], second["flags"])
            r4_log[key] = r4_sample(fr, v, position, design, second["items"])
            position += 1
            # R7
            for q, (rs, cs) in {"all": (slice(None), slice(None)), **quarter_slices()}.items():
                for n in D.WINDOWS:
                    got = int((v["counts"][n][rs, cs] > 0).sum())
                    ref = windows_ref[(p.cube, md.isoformat(), n, q)]
                    if got != int(ref["n_clear_strict"]):
                        raise CheckFailed("R7", f"{key} {q} {n} days: {got} pixels covered, "
                                                f"windows.csv {ref['n_clear_strict']}")
            # R8, coverage and boundary per test quarter
            lab = fr["label"]
            for q, (rs, cs) in quarter_slices().items():
                ql, qf = lab[rs, cs], v["flags"][rs, cs]
                sup = tuple(int((ql == k).sum()) for k in range(len(D.CLASSES)))
                if min(sup) < design.MIN_SUPPORT or support.get(
                        (p.cube, md.isoformat(), q)) != sup:
                    raise CheckFailed("R8", f"{key} {q}: support {sup}, the near-infrared "
                                            f"post's {support.get((p.cube, md.isoformat(), q))}")
                qw, qn = v["window"][rs, cs], v["nviews"][rs, cs]
                for k, name in enumerate(LABEL_CLASSES):
                    m = (ql == k) if name != "ignored" else (ql == K.IGNORE)
                    coverage.append({"cube": p.cube, "map_date": md.isoformat(), "quarter": q,
                                     "class": name, "pixels": int(m.sum()),
                                     **{f"window_{n}": int((m & (qw == n)).sum())
                                        for n in D.WINDOWS},
                                     "window_none": int((m & (qw == 0)).sum()),
                                     "by_views": json.dumps({str(int(x)): int(y) for x, y in zip(
                                         *np.unique(qn[m], return_counts=True))})})
                bnd = [int(((ql == k) & (qf == 1)).sum()) for k in range(len(D.CLASSES))]
                inr = [int(((ql == k) & (qf == 0)).sum()) for k in range(len(D.CLASSES))]
                if [b + i for b, i in zip(bnd, inr)] != list(sup):
                    raise CheckFailed("R9", f"{key} {q}: boundary and interior don't sum")
                quarters.append({"cube": p.cube, "place": pi, "date": md.isoformat(),
                                 "quarter": q, "boundary": sum(bnd), "labelled": sum(sup),
                                 "by_class": (bnd, inr),
                                 "ignored_near": int((v["ignored_near"][rs, cs]
                                                      & (ql != K.IGNORE)).sum()),
                                 "covered_30": bool((v["counts"][30][rs, cs] > 0).all()),
                                 "covered_60": bool((v["counts"][60][rs, cs] > 0).all()),
                                 "covered_90": bool((v["counts"][90][rs, cs] > 0).all())})
            # the classification layer by label class, over the 90 days
            labcode = np.where(lab == K.IGNORE, len(D.CLASSES), lab).astype(np.int64)
            for r in lists[90]:
                cls = S.classes_on_grid(*scl[r["item_id"]], grid, cache)[0]
                clsbycls[p.cube] += np.bincount((labcode * 12 + cls).ravel(),
                                                minlength=len(LABEL_CLASSES) * 12
                                                ).reshape(len(LABEL_CLASSES), 12)
            for b, (lo_, hi_, n_) in v["ranges"].items():
                s2_range[(p.cube, b)] += (lo_, hi_, n_)
            for b, (n_out, n_none) in v["nodata"].items():
                s2_nodata[(p.cube, b)] += (n_out, n_none)
            # the offset, on frames covered at every pixel
            if v["mask"].all():
                k04 = D.BANDS.index("B04")
                rr, cc, _ = lidx
                cell_r = np.full(lshape, -1, np.int64)
                cell_c = np.full(lshape, -1, np.int64)
                ii, jj = np.meshgrid(np.arange(grid.height), np.arange(grid.width),
                                     indexing="ij")
                cell_r[rr[::-1, ::-1].ravel(), cc[::-1, ::-1].ravel()] = ii[::-1, ::-1].ravel()
                cell_c[rr[::-1, ::-1].ravel(), cc[::-1, ::-1].ravel()] = jj[::-1, ::-1].ravel()
                comp04 = v["comp"][k04][cell_r, cell_c].astype(np.float64)
                red = v["avg"][D.FUSION_DISK.index("red")][cell_r, cell_c].astype(np.float64)
                for arr, name in ((v["comp"][k04], "B04"), (v["avg"][D.FUSION_DISK.index("red")],
                                                             "red")):
                    if not np.array_equal(arr, arr[cell_r, cell_c][rr, cc]):
                        raise CheckFailed("R6", f"{key}: a 10 m cell's pixels differ in {name}")
                res = phase_correlation(comp04[1:-1, 1:-1], red[1:-1, 1:-1])
                row = {"cube": p.cube, "map_date": md.isoformat()}
                if "undefined" in res:
                    row["undefined"] = res["undefined"]
                else:
                    row.update(east_m=res["cols"] * 10, north_m=-res["rows"] * 10,
                               peak=res["peak"])
                offsets.append(row)
            # the frame
            arrays = {"sr": sr, "averaged": v["avg"], "composite": v["comp"],
                      "composite_bands": np.array(D.BANDS), "mask": v["mask"],
                      "window": v["window"], "views": v["nviews"], "boundary": v["flags"],
                      "label": lab}
            rel = f"frames/{p.cube}_{md.isoformat()}.npz"
            saved = save_frame(store / rel, arrays)
            with np.load(io.BytesIO(saved), allow_pickle=False) as z:
                back = {k: z[k] for k in z.files}
            if set(back) != set(arrays) or any(
                    back[k].dtype != np.asarray(arrays[k]).dtype or
                    not np.array_equal(back[k], arrays[k]) for k in arrays):
                raise CheckFailed("R5", f"{key}: the saved frame differs from what was built")
            frame_hashes.append((S.sha256_bytes(saved), rel))
            frames_log[key] = {"acquisitions": {str(n): [r["item_id"] for r in lists[n]]
                                                for n in D.WINDOWS},
                               "used": v["used"], "latest_day": v["latest"]}
            log(f"{key}: {len(v['used'])} items used, {int(v['mask'].sum())} pixels covered")
        cells_by_n[p.cube] = {str(int(k)): int(n) for k, n in zip(
            *np.unique(v["cells"], return_counts=True))}
    # R7 totals
    for n in D.WINDOWS:
        got = sum(q[f"covered_{n}"] for q in quarters)
        if got != design.COVERED_ALL[n]:
            raise CheckFailed("R7", f"{got} quarters covered within {n} days, not "
                                    f"{design.COVERED_ALL[n]}")
    covered_frames = collections.Counter(o["cube"] for o in offsets)
    if dict(covered_frames) != {k: n for k, n in design.OFFSET_FRAMES.items() if n}:
        raise CheckFailed("R7", f"frames covered at every pixel {dict(covered_frames)}, not "
                                f"{design.OFFSET_FRAMES}")
    folds30 = {q: sum(x["covered_30"] for x in quarters if x["quarter"] == q) for q in QUARTERS}
    if folds30 != design.COVERED_30_FOLDS:
        raise CheckFailed("R7", f"quarters covered within 30 days by fold {folds30}")
    # R9: the halves
    for q in QUARTERS:
        mine = [x for x in quarters if x["quarter"] == q]
        order = sorted(mine, key=functools.cmp_to_key(compare_halves))
        theirs = K.halves([(x["place"], x["date"], x["boundary"], x["labelled"],
                            (x["cube"], x["date"])) for x in mine])
        if [(x["cube"], x["date"]) for x in order] != theirs or len(set(theirs)) != len(mine):
            raise CheckFailed("R9", f"fold {q}: the halves differ from the check's")
        for rank, x in enumerate(order, start=1):
            x["rank"], x["half"] = rank, ("more" if rank <= len(order) // 2 else "other")
    # tables
    boundary_rows = [{"cube": x["cube"], "map_date": x["date"], "quarter": x["quarter"],
                      **{f"boundary_{c}": x["by_class"][0][k] for k, c in enumerate(D.CLASSES)},
                      **{f"interior_{c}": x["by_class"][1][k] for k, c in enumerate(D.CLASSES)},
                      "share": f"{x['boundary']}/{x['labelled']}", "half": x["half"],
                      "rank": x["rank"], "ignored_near": x["ignored_near"]} for x in quarters]
    cls_rows = [{"cube": cube, "label_class": LABEL_CLASSES[k],
                 **{f"class_{j}": int(m[k, j]) for j in range(12)}}
                for cube, m in clsbycls.items() for k in range(len(LABEL_CLASSES))]
    per_place = collections.defaultdict(list)
    for o in offsets:
        if "undefined" not in o:
            per_place[o["cube"]].append(o)
    def spread(v_, k):
        return json.dumps([float(np.median([o[k] for o in v_])), min(o[k] for o in v_),
                           max(o[k] for o in v_)] if v_ else None)

    off_rows = offsets + [{"cube": p.cube, "summary": "place", "frames": len(per_place[p.cube]),
                           "east_m": spread(per_place[p.cube], "east_m"),
                           "north_m": spread(per_place[p.cube], "north_m")}
                          for p in design.PLACES]
    listed = inputs + ([(archive[0]["archive_sha256"], design.LABELS_ZIP)] if archive else [])
    tables = {
        "inputs.sha256": "".join(f"{h}  {r}\n" for h, r in listed).encode(),
        "frames.sha256": "".join(f"{h}  {r}\n" for h, r in frame_hashes).encode(),
        "coverage.csv": S.csv_bytes(list(coverage[0]), coverage),
        "classification_by_class.csv": S.csv_bytes(list(cls_rows[0]), cls_rows),
        "boundary.csv": S.csv_bytes(list(boundary_rows[0]), boundary_rows),
        "offsets.csv": S.csv_bytes(["cube", "map_date", "summary", "frames", "east_m",
                                    "north_m", "peak", "undefined"], off_rows),
    }
    boundary_problems(tables["boundary.csv"], kcounts, design)
    if git:
        after = git()
        S.check_commit(after, "before writing")
        if after["commit"] != state["commit"]:
            raise CheckFailed("R14", "the commit changed during the build")
    if {S.relative(f_, D.REPO): S.sha256(f_) for f_ in CODE_FILES} != code:
        raise CheckFailed("R14", "the code files changed during the build")
    audit = {
        "step": "build", "checks": {c: "pass" for c in D.CHECKS[:9]} | {"R14": "build part"},
        "git": state, "code_sha256": code,
        "reproduction": not require_plan, "counts_files_sha256": counts_files,
        "plan_sha256": plan, "references_sha256": refs, "items_csv_sha256": digest,
        "fetch_audit_sha256": S.sha256_bytes(fa_raw),
        "records_sha256": {name: S.sha256_bytes(raw) for name, raw in tables.items()}
        | {"bands.csv": bands_sha},
        "frames": frames_log, "r4": r4_log, "edges": edges, "cells_by_n": cells_by_n,
        "early_labels": archive,
        "range_counts": {"pf_sr_below_1_above_10000": sr_range.tolist(),
                         "sentinel2_below_0_above_1_views": {
                             f"{k[0]} {k[1]}": v_.tolist() for k, v_ in s2_range.items()}},
        "dn0_views_left_out_and_pixels_with_none": {
            f"{k[0]} {k[1]}": v_.tolist() for k, v_ in s2_nodata.items() if v_.any()},
        "software": S.versions(), "seconds": round(time.time() - t0, 1)}
    for name, raw in tables.items():
        S.write_atomic(runs / name, raw)
    S.write_atomic(runs / "build_audit.json", S.json_bytes(audit))
    log(f"build: {len(frame_hashes)} frames ({audit['seconds']} s)")
    return audit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--store", type=Path, default=D.STORE)
    ap.add_argument("--without-git", action="store_true")
    ap.add_argument("--without-plan", action="store_true",
                    help="a reproduction from a copy without the plan, recorded as such")
    a = ap.parse_args(argv)
    try:
        build(store=a.store, check_inputs=a.check_inputs, require_plan=not a.without_plan,
              git=None if a.without_git else S.git_state)
    except CheckFailed as e:
        print(f"stopped: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
