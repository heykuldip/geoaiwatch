"""Read the Sentinel-2 band windows and product metadata the build needs, into a store outside git.

    python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_fetch.py

For each of the count's kept items with at least one Fusion pixel whose view is strict clear, the
item's MTD_MSIL2A.xml is read by one signed S3 request, its ten bands are found in the metadata's
own list of image files, and each band's window over the frame is read and stored: the four 10 m
bands in <item>_10m.tif and the six 20 m bands in <item>_20m.tif, deflated, each band tagged with
its source, and the metadata as read in <item>.xml. Every file is bound to its item by content
(check R2), and each band's window is compared with what was read after it is written. Items
already stored are checked again without a read. runs/bands.csv lists every band window and the
items not read; runs/fetch_audit.json records the counts, the code and the table's SHA-256. A
failed item is listed and the step exits with status 2. The S3 keys are read from CDSE_S3_KEY and
CDSE_S3_SECRET and are not written anywhere.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import datetime as dt
import hashlib
import hmac
import io
import json
import math
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile
from rasterio.session import DummySession
from rasterio.transform import Affine
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pixels_or_colors_design as D  # noqa: E402
import s2_availability as S  # noqa: E402

CheckFailed = S.CheckFailed
CODE_FILES = (Path(__file__), Path(D.__file__)) + tuple(S.CODE_FILES)
S3_HOST = "eodata.dataspace.copernicus.eu"
S3_REGION = "us-east-1"          # GDAL's default, which the count's reads used against CDSE
THREADS = 4
ATTEMPTS = 3
WAIT_S = 5.0
BAND_FIELDS = ("cube", "place", "item_id", "day", "platform", "status", "reason", "band",
               "pixel_m", "source", "path", "band_index", "col_off", "row_off", "width",
               "height", "transform", "crs", "window_sha256", "file_sha256", "offset",
               "quantification", "metadata_source", "metadata_path", "metadata_sha256",
               "product", "baseline", "special_values", "error")
SENSED_RE = re.compile(r"_MSIL2A_(\d{8}T\d{6})_")
BAND_ID_RE = re.compile(r"B(\d{1,2}A?)")
UNREAD = "no Fusion pixel with a strict-clear view"


# signed S3 reads of small files

def sigv4_headers(method: str, host: str, path: str, key: str, secret: str, region: str,
                  when: dt.datetime, extra: dict | None = None) -> dict:
    """Headers for an S3 request with an empty body, signed with Signature Version 4."""
    amz_date, day = when.strftime("%Y%m%dT%H%M%SZ"), when.strftime("%Y%m%d")
    payload = hashlib.sha256(b"").hexdigest()
    headers = {"host": host, "x-amz-content-sha256": payload, "x-amz-date": amz_date}
    headers.update({k.lower(): v for k, v in (extra or {}).items()})
    names = sorted(headers)
    canonical = "\n".join([method, urllib.parse.quote(path, safe="/-_.~"), "",
                           "".join(f"{n}:{headers[n].strip()}\n" for n in names),
                           ";".join(names), payload])
    scope = f"{day}/{region}/s3/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope,
                         hashlib.sha256(canonical.encode()).hexdigest()])

    def h(k: bytes, m: str) -> bytes:
        return hmac.new(k, m.encode(), hashlib.sha256).digest()

    k = h(h(h(h(("AWS4" + secret).encode(), day), region), "s3"), "aws4_request")
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    headers["authorization"] = (f"AWS4-HMAC-SHA256 Credential={key}/{scope}, "
                                f"SignedHeaders={';'.join(names)}, Signature={sig}")
    return headers


def read_small(href: str, secrets: tuple) -> bytes:
    """A whole small file: an s3:// object by a signed GET, or a local file."""
    if href.startswith("s3://"):
        path = "/" + href[len("s3://"):]
        headers = sigv4_headers("GET", S3_HOST, path, secrets[0], secrets[1], S3_REGION,
                                dt.datetime.now(dt.timezone.utc))
        url = f"https://{S3_HOST}{urllib.parse.quote(path, safe='/-_.~')}"
        req = urllib.request.Request(url, headers={k: v for k, v in headers.items()
                                                   if k != "host"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()
    return Path(S.gdal_path(href)).read_bytes()


# the product metadata

def band_name(physical: str) -> str:
    """The metadata's physical band name as this post writes it: B2 as B02, B8A as B8A."""
    m = BAND_ID_RE.fullmatch(physical)
    if not m:
        raise ValueError(f"a band name this script doesn't know: {physical!r}")
    n = m.group(1)
    return f"B{int(n):02d}" if n.isdigit() else f"B{n}"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _one_number(values: list, what: str) -> float:
    if len(values) != 1:
        raise ValueError(f"{what} appears {len(values)} times, not once")
    try:
        v = float(values[0])
    except ValueError:
        raise ValueError(f"{what} {values[0]!r} is not a number") from None
    if not math.isfinite(v):
        raise ValueError(f"{what} {values[0]!r} is not finite")
    return v


def parse_metadata(raw: bytes) -> dict:
    """The product, baseline, quantification value, each band's offset, the special values and
    the image files, from MTD_MSIL2A.xml's own lists; a value missing, repeated, not finite or a
    quantification value not positive is a ValueError."""
    root = ET.fromstring(raw)
    found = collections.defaultdict(list)
    for e in root.iter():
        found[_local(e.tag)].append(e)
    text = {k: [(e.text or "").strip() for e in v] for k, v in found.items()}
    products = text.get("PRODUCT_URI", [])
    baselines = text.get("PROCESSING_BASELINE", [])
    if len(products) != 1 or len(baselines) != 1:
        raise ValueError(f"{len(products)} PRODUCT_URI and {len(baselines)} PROCESSING_BASELINE")
    quant = _one_number(text.get("BOA_QUANTIFICATION_VALUE", []), "BOA_QUANTIFICATION_VALUE")
    if quant <= 0:
        raise ValueError(f"BOA_QUANTIFICATION_VALUE {quant} is not positive")
    names = {}
    for e in found.get("Spectral_Information", []):
        bid, phys = e.attrib.get("bandId"), e.attrib.get("physicalBand")
        if bid is None or phys is None:
            raise ValueError("a Spectral_Information without bandId or physicalBand")
        if bid in names:
            raise ValueError(f"band id {bid} listed twice")
        names[bid] = band_name(phys)
    if len(set(names.values())) != len(names):
        raise ValueError("a band name listed under two band ids")
    by_name = collections.defaultdict(list)
    for e in found.get("BOA_ADD_OFFSET", []):
        bid = e.attrib.get("band_id")
        if bid not in names:
            raise ValueError(f"BOA_ADD_OFFSET for band id {bid!r}, not in the band list")
        by_name[names[bid]].append((e.text or "").strip())
    offsets = {b: _one_number(by_name.get(b, []), f"BOA_ADD_OFFSET of {b}") for b in D.BANDS}
    special = []
    for e in found.get("Special_Values", []):
        kids = {_local(c.tag): (c.text or "").strip() for c in e}
        special.append((kids.get("SPECIAL_VALUE_TEXT", ""), kids.get("SPECIAL_VALUE_INDEX", "")))
    return {"product": products[0].removesuffix(".SAFE"), "baseline": baselines[0],
            "quantification": quant, "offsets": offsets, "special": special,
            "image_files": text.get("IMAGE_FILE", [])}


def safe_root(href: str, item_id: str) -> str:
    """The item's SAFE folder, from its SCL path; the folder's name is the item's ID."""
    i = href.find(".SAFE/")
    if i < 0:
        raise ValueError("the SCL path has no .SAFE folder")
    root = href[:i + len(".SAFE")]
    if root.rsplit("/", 1)[-1] != item_id.removesuffix(".SAFE") + ".SAFE":
        raise ValueError("the SCL path's SAFE folder is not named for the item")
    return root


def band_sources(meta: dict, row: dict, root: str) -> dict:
    """Each band's source path, from the metadata's list of image files; each named for the
    item's tile and sensing time and the band at its native pixel size."""
    m = SENSED_RE.search(row["item_id"])
    if not m:
        raise ValueError("no sensing time in the item ID")
    stem = f"T{row['tile']}_{m.group(1)}_"
    out = {}
    for b in D.BANDS:
        size = D.PIXEL_M[b]
        hits = [f for f in meta["image_files"] if f.endswith(f"_{b}_{size}m")]
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} image files for {b} at {size} m")
        f = hits[0]
        if f"/IMG_DATA/R{size}m/" not in f or not f.rsplit("/", 1)[-1].startswith(stem):
            raise ValueError(f"{b}'s image file {f.rsplit('/', 1)[-1]} is not the item's "
                             f"{stem}{b}_{size}m")
        out[b] = f"{root}/{f}.jp2"
    return out


# windows

def exact_window(grid_transform: tuple, width: int, height: int, t, px: int) -> tuple:
    """The window of a source grid of px metres that covers the frame: floor and ceiling on the
    source's transform, computed in whole millimetres. Returns col_off, row_off, width, height."""
    a, _, c, _, e, f = (S.millimetres(v) for v in grid_transform)
    sa, sc, se, sf = (S.millimetres(v) for v in (t.a, t.c, t.e, t.f))
    if sa != px * 1000 or se != -px * 1000 or t.b != 0 or t.d != 0:
        raise ValueError(f"source transform {tuple(t)[:6]}, not {px} m north-up")
    left, right, top, bottom = c, c + a * width, f, f + e * height
    step = -se
    c0, c1 = (left - sc) // sa, -((sc - right) // sa)
    r0, r1 = (sf - top) // step, -((bottom - sf) // step)
    return c0, r0, c1 - c0, r1 - r0


def shifted(t, c0: int, r0: int):
    """The transform of a window starting at column c0 and row r0 of a grid with transform t: t
    composed with a translation, written out so that it doesn't depend on affine's version."""
    return Affine(t.a, t.b, t.a * c0 + t.b * r0 + t.c, t.d, t.e, t.d * c0 + t.e * r0 + t.f)


def read_band(path: str, grid, px: int) -> tuple:
    """A band's window over the frame, zeros where it reaches beyond the file; with its offsets,
    the window's transform and the source's size and transform."""
    with rasterio.open(path) as s:
        if s.count != 1 or s.dtypes[0] != "uint16":
            raise ValueError(f"{s.count} bands of {s.dtypes[0]}, not one of uint16")
        epsg = s.crs.to_epsg() if s.crs else None
        if epsg != grid.epsg:
            raise ValueError(f"CRS EPSG:{epsg}, not EPSG:{grid.epsg}")
        t = s.transform
        c0, r0, w, h = exact_window(grid.transform, grid.width, grid.height, t, px)
        out = np.zeros((h, w), np.uint16)
        rr0, rr1 = max(r0, 0), min(r0 + h, s.height)
        cc0, cc1 = max(c0, 0), min(c0 + w, s.width)
        if rr1 > rr0 and cc1 > cc0:
            out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = s.read(
                1, window=Window(cc0, rr0, cc1 - cc0, rr1 - rr0))
        wt = shifted(t, c0, r0)
        return out, (c0, r0, w, h), wt, (s.width, s.height), tuple(t)[:6]


def window_problems(grid, wt, shape: tuple, px: int) -> list:
    """R2 on a window's grid: its origin on a whole multiple of px in millimetres, and every Fusion
    pixel's centre inside it."""
    out = []
    if S.millimetres(wt.c) % (px * 1000) or S.millimetres(wt.f) % (px * 1000):
        out.append(f"origin {wt.c}, {wt.f} not on a multiple of {px} m")
    _, _, inside = S.containing(grid, wt, shape)
    if not inside.all():
        out.append(f"{int((~inside).sum())} Fusion centres outside the {px} m window")
    return out


def array_sha256(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a, dtype="<u2")
    return hashlib.sha256(f"{a.shape[0]}x{a.shape[1]}:".encode() + a.tobytes()).hexdigest()


def bands_tif(arrays: list, wt, epsg: int, tags: list) -> bytes:
    profile = {"driver": "GTiff", "width": arrays[0].shape[1], "height": arrays[0].shape[0],
               "count": len(arrays), "dtype": "uint16", "crs": CRS.from_epsg(epsg),
               "transform": wt, "compress": "deflate", "nodata": 0}
    with MemoryFile() as mem:
        with mem.open(**profile) as d:
            for i, (a, tg) in enumerate(zip(arrays, tags), start=1):
                d.write(a, i)
                d.update_tags(i, **tg)
        return mem.read()


def stored_bands(raw: bytes) -> list:
    """Each band of a stored file: its tags, array, transform, shape and CRS."""
    out = []
    with MemoryFile(raw) as mem, mem.open() as s:
        epsg = s.crs.to_epsg() if s.crs else None
        if s.dtypes[0] != "uint16" or len(set(s.dtypes)) != 1:
            raise ValueError(f"stored bands of {s.dtypes}, not uint16")
        for i in range(1, s.count + 1):
            out.append({"tags": s.tags(i), "array": s.read(i), "transform": s.transform,
                        "shape": (s.height, s.width), "epsg": epsg})
    return out


# one item

def item_files(row: dict) -> dict:
    base = f"bands/{row['cube']}/{row['item_id']}"
    return {"10m": f"{base}_10m.tif", "20m": f"{base}_20m.tif", "xml": f"{base}.xml"}


def scl_grid(row: dict):
    vals = [float(v) for v in row["transform"].split()]
    return Affine(*vals), (int(row["height"]), int(row["width"]))


def bound_metadata(raw: bytes, row: dict) -> dict:
    meta = parse_metadata(raw)
    if meta["product"] != row["item_id"].removesuffix(".SAFE"):
        raise ValueError(f"the metadata names product {meta['product']}, not the item")
    if meta["baseline"] != row["baseline"]:
        raise ValueError(f"the metadata's baseline {meta['baseline']}, items.csv's "
                         f"{row['baseline']}")
    if meta["baseline"].split(".")[0] != D.BASELINE_MAJOR:
        raise ValueError(f"baseline {meta['baseline']}, not 05.xx")
    return meta


def check_stored(row: dict, grid, store: Path, files: dict, sources: dict, meta_raw: bytes,
                 expect: dict | None = None, raws: dict | None = None) -> list:
    """R2 on an item's stored files, offline: each band's tags name its source and band, each
    window lies where the frame needs it, the 20 m windows on the item's classification window
    and the 10 m windows on one grid; returns the bands' rows. expect: each band's SHA-256 as
    just read from its source; raws: the files' bytes, where the caller has read them."""
    meta = bound_metadata(meta_raw, row)
    scl_t, scl_shape = scl_grid(row)
    rows, grids = [], {}
    for size, names in (("10m", D.BANDS_10), ("20m", D.BANDS_20)):
        raw = raws[size] if raws is not None else (store / files[size]).read_bytes()
        bands = stored_bands(raw)
        if [b["tags"].get("BAND") for b in bands] != list(names):
            raise ValueError(f"{files[size]} holds bands {[b['tags'].get('BAND') for b in bands]}"
                             f", not {list(names)}")
        px = 10 if size == "10m" else 20
        for i, (b, name) in enumerate(zip(bands, names), start=1):
            tg, wt = b["tags"], b["transform"]
            if tg.get("SOURCE") != sources[name]:
                raise ValueError(f"{name}'s source is not the metadata's image file")
            if b["epsg"] != grid.epsg:
                raise ValueError(f"{name}: EPSG:{b['epsg']}, not EPSG:{grid.epsg}")
            src_t = Affine(*[float(v) for v in tg["SOURCE_TRANSFORM"].split()])
            c0, r0, w, h = exact_window(grid.transform, grid.width, grid.height, src_t, px)
            if (int(tg["COL_OFF"]), int(tg["ROW_OFF"]), b["shape"][1], b["shape"][0]) != (
                    c0, r0, w, h) or wt != shifted(src_t, c0, r0):
                raise ValueError(f"{name}: the window isn't the one the frame's bounds give")
            sw, sh = int(tg["SOURCE_WIDTH"]), int(tg["SOURCE_HEIGHT"])
            a = b["array"]
            beyond = np.ones(a.shape, bool)
            rs, re_ = max(-r0, 0), min(sh - r0, h)
            cs, ce = max(-c0, 0), min(sw - c0, w)
            if re_ > rs and ce > cs:
                beyond[rs:re_, cs:ce] = False
            if a[beyond].any():
                raise ValueError(f"{name}: values where the window reaches beyond the file")
            bad = window_problems(grid, wt, b["shape"], px)
            if bad:
                raise ValueError(f"{name}: " + "; ".join(bad))
            digest = array_sha256(a)
            if tg.get("WINDOW_SHA256") != digest or (expect is not None and
                                                      expect[name] != digest):
                raise ValueError(f"{name}: the stored window differs from the one read")
            grids.setdefault(size, set()).add((tuple(wt)[:6], b["shape"]))
            rows.append({"band": name, "pixel_m": px, "source": sources[name],
                         "path": files[size], "band_index": i, "col_off": c0, "row_off": r0,
                         "width": w, "height": h,
                         "transform": " ".join(repr(v) for v in tuple(wt)[:6]),
                         "crs": f"EPSG:{grid.epsg}", "window_sha256": digest,
                         "file_sha256": S.sha256_bytes(raw),
                         "offset": repr(meta["offsets"][name]),
                         "quantification": repr(meta["quantification"])})
    if len(grids["10m"]) != 1:
        raise ValueError("the four 10 m windows don't share one grid")
    if grids["20m"] != {(tuple(scl_t)[:6], scl_shape)}:
        raise ValueError("the 20 m windows aren't on the item's classification window")
    common = {"metadata_path": files["xml"], "metadata_sha256": S.sha256_bytes(meta_raw),
              "product": meta["product"], "baseline": meta["baseline"],
              "special_values": json.dumps(meta["special"])}
    return [{**r, **common} for r in rows]


def fetch_item(row: dict, grid, store: Path, secrets: tuple, attempts: int = ATTEMPTS,
               wait: float = WAIT_S) -> tuple:
    """Read one item's metadata and band windows from the source; store and check them, or, where
    they are stored already, require the stored files to equal what was just read: 'read' or
    'verified', with the bands' rows. Nothing stored is trusted without a fresh read."""
    files = item_files(row)
    root = safe_root(row["href"], row["item_id"])
    meta_src = f"{root}/MTD_MSIL2A.xml"
    present = all((store / f).exists() for f in files.values())   # partly stored: written again

    def retry(fn):
        for attempt in range(attempts):
            try:
                return fn()
            except (RasterioError, OSError):
                if attempt == attempts - 1:
                    raise
                time.sleep(wait * 3 ** attempt)

    meta_raw = retry(lambda: read_small(meta_src, secrets))
    sources = band_sources(bound_metadata(meta_raw, row), row, root)
    read, expect = {}, {}
    with rasterio.Env(session=DummySession(), **S.GDAL_OPTIONS):
        for b in D.BANDS:
            read[b] = retry(lambda b=b: read_band(S.gdal_path(sources[b]), grid, D.PIXEL_M[b]))
    for size, names in (("10m", D.BANDS_10), ("20m", D.BANDS_20)):
        arrays, tags = [], []
        for b in names:
            arr, (c0, r0, w, h), wt, (sw, sh), st = read[b]
            expect[b] = array_sha256(arr)
            arrays.append(arr)
            tags.append({"BAND": b, "SOURCE": sources[b], "COL_OFF": str(c0),
                         "ROW_OFF": str(r0), "SOURCE_WIDTH": str(sw), "SOURCE_HEIGHT": str(sh),
                         "SOURCE_TRANSFORM": " ".join(repr(v) for v in st),
                         "WINDOW_SHA256": expect[b]})
        wts = {tuple(read[b][2])[:6] for b in names}
        if len(wts) != 1:
            raise ValueError(f"the {size} bands' windows differ")
        if not present:
            S.write_atomic(store / files[size], bands_tif(arrays, read[names[0]][2], grid.epsg,
                                                          tags))
    if present:
        if (store / files["xml"]).read_bytes() != meta_raw:
            raise ValueError("the stored metadata differs from the source's")
    else:
        S.write_atomic(store / files["xml"], meta_raw)
    rows = check_stored(row, grid, store, files, sources, meta_raw, expect)
    return ("verified" if present else "read"), [{**r, "metadata_source": meta_src}
                                                 for r in rows]


# the step

def gdal_environment(process_env) -> dict:
    """GDAL's S3 options as process environment variables, set before any thread starts: an
    option rasterio sets inside a worker thread's Env stays with that thread, and GDAL decodes a
    JPEG 2000 window that spans several tiles in threads of its own, which would then send their
    requests to AWS's endpoint instead of CDSE's."""
    for k, v in S.GDAL_OPTIONS.items():
        process_env[k] = v
    return {k: process_env[k] for k in S.GDAL_OPTIONS}


def load_items(out: Path, design=D, raws: dict | None = None) -> tuple:
    """items.csv, bound to the count's audits and the plan's SHA-256; the kept items per place,
    one per platform and day, as many as the plan names, each at baseline 05.xx. raws: the
    three files' bytes, where the caller has read and hashed them."""
    raws = raws or {n: (out / n).read_bytes()
                    for n in ("items.csv", "fetch_audit.json", "count_audit.json")}
    raw = raws["items.csv"]
    digest = S.sha256_bytes(raw)
    fa = json.loads(raws["fetch_audit.json"])
    ca = json.loads(raws["count_audit.json"])
    want = {"the plan": design.ITEMS_CSV_SHA256, "fetch_audit.json": fa.get("items_csv_sha256"),
            "count_audit.json": (ca.get("inputs") or {}).get("items_csv_sha256")}
    bad = [k for k, v in want.items() if v != digest]
    if bad:
        raise CheckFailed("R2", f"items.csv's SHA-256 {digest} differs from {', '.join(bad)}'s")
    items = list(csv.DictReader(io.StringIO(raw.decode())))
    kept, problems = {}, []
    for p in design.PLACES:
        rows = S.kept_rows(items, p.cube)          # stops on two kept items for an acquisition
        if len(rows) != design.KEPT[p.cube]:
            problems.append(f"{p.cube}: {len(rows)} kept items, not {design.KEPT[p.cube]}")
        for r in rows:
            if r["error"] or not r["sha256"]:
                problems.append(f"{r['item_id']}: listed with an error or without a window")
            if r["baseline"].split(".")[0] != design.BASELINE_MAJOR:
                problems.append(f"{r['item_id']}: baseline {r['baseline']}, not 05.xx")
        kept[p.cube] = rows
    if problems:
        raise CheckFailed("R2", problems)
    return digest, fa, kept


def has_clear(row: dict, grid, store: Path, cache: dict) -> bool:
    """Whether the item's stored classification window gives a Fusion pixel a strict-clear
    class; the window must have the SHA-256 and grid items.csv gives."""
    raw = (store / row["path"]).read_bytes()
    if S.sha256_bytes(raw) != row["sha256"]:
        raise CheckFailed("R2", f"{row['path']}: SHA-256 differs from items.csv")
    with MemoryFile(raw) as mem, mem.open() as s:
        arr, t = s.read(1), s.transform
        got = (" ".join(repr(v) for v in tuple(t)[:6]), str(s.width), str(s.height))
    if got != (row["transform"], row["width"], row["height"]):
        raise CheckFailed("R2", f"{row['path']}: grid differs from items.csv")
    cls, _ = S.classes_on_grid(arr, t, grid, cache)
    return bool(np.isin(cls, D.STRICT).any())


def fetch(design=D, den_root: Path = S.config.DEN_HOME, store: Path = D.STORE,
          out: Path = D.AVAILABILITY, runs: Path = D.RUNS, threads: int = THREADS,
          git=S.git_state, environ=None, process_env=None, wait: float = WAIT_S,
          log=print) -> dict:
    t0 = time.time()
    state = git() if git else {"commit": None, "clean": None, "git": "not used"}
    if git:
        S.check_commit(state, "before the fetch")
    S.check_imported()
    code = {S.relative(f, D.REPO): S.sha256(f) for f in CODE_FILES}
    secrets = S.use_keys(environ if environ is not None else os.environ)
    gdal = gdal_environment(process_env if process_env is not None else os.environ)
    store, runs = Path(store), Path(runs)
    digest, fa, kept = load_items(Path(out), design)
    grids = {}
    for p in design.PLACES:
        g = S.fusion_grid(S.Place(p.cube, p.name, p.epsg), den_root)
        if fa["grids"].get(p.cube) != json.loads(json.dumps(g.record())):
            raise CheckFailed("R2", f"{p.cube}: the Fusion grid differs from the count's")
        grids[p.cube] = g
    rows, work, per_place = [], [], {}
    for p in design.PLACES:
        cache = {}
        for r in kept[p.cube]:
            if has_clear(r, grids[p.cube], store, cache):
                work.append(r)
            else:
                rows.append({**base_row(r), "status": "unread", "reason": UNREAD})
    outcome = collections.Counter()
    lock = threading.Lock()

    def one(r):
        try:
            got, bands = fetch_item(r, grids[r["cube"]], store, secrets, wait=wait)
            new = [{**base_row(r), "status": got, **b} for b in bands]
        except Exception as e:  # noqa: BLE001
            got = "failed"
            new = [{**base_row(r), "status": got,
                    "error": S.scrub(f"{type(e).__name__}: {e}", secrets)[:400]}]
        with lock:
            outcome[got] += 1
            rows.extend(new)
            done = sum(outcome.values())
            if done % 25 == 0 or done == len(work):
                log(f"items: {done} of {len(work)} ({dict(outcome)})")

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(one, work))
    rows.sort(key=lambda r: (r["cube"], r["day"], r["platform"], r["item_id"],
                             D.BANDS.index(r["band"]) if r.get("band") else -1))
    for p in design.PLACES:
        mine = [r for r in rows if r["cube"] == p.cube]
        per_place[p.cube] = {s: len({r["item_id"] for r in mine if r["status"] == s})
                             for s in ("read", "verified", "unread", "failed")}
    table = S.csv_bytes(BAND_FIELDS, rows)
    S.write_atomic(runs / "bands.csv", table)
    failures = sum(v["failed"] for v in per_place.values())
    audit = {"step": "fetch", "git": state, "code_sha256": code, "versions": S.versions(),
             "items_csv_sha256": digest, "places": per_place, "failures": failures,
             "bands_csv_sha256": S.sha256_bytes(table), "gdal_options": gdal,
             "seconds": round(time.time() - t0, 1)}
    S.write_atomic(runs / "fetch_audit.json", S.json_bytes(audit))
    log(f"{per_place}; {failures} failed ({audit['seconds']} s)")
    return audit


def base_row(r: dict) -> dict:
    return {"cube": r["cube"], "place": r["place"], "item_id": r["item_id"], "day": r["day"],
            "platform": r["platform"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", type=Path, default=D.STORE)
    ap.add_argument("--without-git", action="store_true",
                    help="for a copy without git: record the code files' SHA-256 only")
    a = ap.parse_args(argv)
    try:
        audit = fetch(store=a.store, git=None if a.without_git else S.git_state)
    except CheckFailed as e:
        print(f"stopped: {e}")
        return 2
    if audit["failures"]:
        print(f"stopped: {audit['failures']} items failed; runs/bands.csv lists them")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
