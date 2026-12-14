"""Count clear Sentinel-2 views at the four places, from each scene's classification layer.

    python posts/2026-12-pixels-or-colors/scripts/s2_availability.py fetch
    python posts/2026-12-pixels-or-colors/scripts/s2_availability.py count

fetch lists every Level-2A item of CDSE's catalogue over each place's window from 2017-10-03 to
2019-11-30, keeps one item per acquisition (platform and UTC day) among the tiles in the place's
own UTM zone, and stores each kept item's SCL_20m over the window as a deflated GeoTIFF in a
store outside git. items.csv lists every
item, with the window, transform and SHA-256 of each kept one; a failed item is listed with its
error and the step exits with status 2. The S3 keys are read from CDSE_S3_KEY and
CDSE_S3_SECRET and are not written anywhere.

count reads the stored windows alone. Each Fusion pixel takes the class of the 20 m pixel
containing its centre, computed exactly from the transforms in whole millimetres, so that a
centre on an edge takes the pixel east and south of it; class 0 outside the window. windows.csv
gives, per place, map date, window of 30, 60 or 90 days ending the day before the map date, and
quarter, the acquisitions and the share of pixels with at least one clear view, strict (classes
4, 5, 6) and broad (also 2, 7, 11). The per-pixel counts go to the store, their SHA-256 to
counts.sha256.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import dataclasses
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile
from rasterio.session import DummySession
from rasterio.warp import transform as warp_points
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

import geoaiwatch
from geoaiwatch import config

POST = Path(__file__).resolve().parents[1]
REPO = POST.parents[1]
OUT = POST / "artifacts" / "availability"
STORE = REPO / "data" / "pixels-or-colors"

STAC_URL = "https://stac.dataspace.copernicus.eu/v1/search"
COLLECTION = "sentinel-2-l2a"
ASSET = "SCL_20m"
KEY_VARS = ("CDSE_S3_KEY", "CDSE_S3_SECRET")
GDAL_OPTIONS = {
    "AWS_S3_ENDPOINT": "eodata.dataspace.copernicus.eu",
    "AWS_HTTPS": "YES",
    "AWS_VIRTUAL_HOSTING": "FALSE",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "3",
    "GDAL_HTTP_TIMEOUT": "120",
}
PAGE_LIMIT = 100
MAX_PAGES = 200
THREADS = 4
ATTEMPTS = 3
WAIT_S = 5.0

FIRST_DAY, LAST_DAY = dt.date(2017, 10, 3), dt.date(2019, 11, 30)
MAP_DATES = tuple(dt.date(y, m, 1) for y in (2018, 2019) for m in range(1, 13))
WINDOWS = (30, 60, 90)
STRICT = (4, 5, 6)
BROAD = (2, 4, 5, 6, 7, 11)
N_CLASSES = 12
SCL_PIXEL = 20.0
MM_TOLERANCE = 1e-4                 # metres from a whole millimetre, for a transform's values
QUARTERS = ("all",) + tuple(config.QUADS)

OUTPUTS_FETCH = ("items.csv", "fetch_audit.json")
OUTPUTS_COUNT = ("windows.csv", "counts.sha256", "count_audit.json")
CODE_FILES = (Path(__file__),) + tuple(
    REPO / "src" / "geoaiwatch" / n for n in ("__init__.py", "config.py"))

ITEM_FIELDS = ("cube", "place", "item_id", "platform", "datetime", "day", "tile", "baseline",
               "processed", "holds_window", "href", "kept", "reason", "path", "width", "height",
               "transform", "crs", "sha256", "error")
WINDOW_FIELDS = ("cube", "place", "map_date", "window_days", "quarter", "acquisitions",
                 "n_pixels", "n_clear_strict", "n_clear_broad", "share_clear_strict",
                 "share_clear_broad")

DATE_RE = re.compile(r"(\d{4})[-_](\d{2})[-_](\d{2})")
TILE_RE = re.compile(r"_T(\d{2}[A-Z]{3})_")
MGRS_RE = re.compile(r"(\d{2})([C-HJ-NP-X])[A-HJ-NP-Z]{2}")
BASELINE_RE = re.compile(r"_N(\d{4})_")
STAMP_RE = re.compile(r"_(\d{8}T\d{6})")
SHA_RE = re.compile(r"[0-9a-f]{64}")


class CheckFailed(RuntimeError):
    def __init__(self, check: str, problems):
        self.check = check
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        shown = "; ".join(self.problems[:20])
        more = f" (and {len(self.problems) - 20} more)" if len(self.problems) > 20 else ""
        super().__init__(f"{check} failed: {shown}{more}")


@dataclasses.dataclass(frozen=True)
class Place:
    cube: str
    name: str
    epsg: int


PLACES = (
    Place("6466_3380_13", "Renshou", 32648),
    Place("6730_3430_13", "Fengcheng", 32650),
    Place("6813_3313_13", "Yangzhou", 32650),
    Place("7026_3201_13", "Andong", 32652),
)


@dataclasses.dataclass(frozen=True)
class Grid:
    cube: str
    epsg: int
    width: int
    height: int
    transform: tuple
    bounds: tuple
    corners: tuple
    bbox: tuple
    path: str
    sha256: str

    def record(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "epsg": self.epsg,
                "width": self.width, "height": self.height, "transform": list(self.transform),
                "bounds": list(self.bounds), "corners_lonlat": [list(c) for c in self.corners],
                "bbox_lonlat": list(self.bbox)}


# small helpers

def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def relative(path: Path, root: Path) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def code_hashes(files=CODE_FILES) -> dict:
    return {relative(f, REPO): sha256(f) for f in files}


def check_imported(modules=(geoaiwatch, config)) -> None:
    """The shared modules this process imported are the files the audit hashes."""
    bad = [m.__name__ for m in modules if sha256(m.__file__) !=
           sha256(REPO / "src" / "geoaiwatch" / Path(m.__file__).name)]
    if bad:
        raise CheckFailed("code", f"{', '.join(bad)} imported from files other than src/'s")


def versions() -> dict:
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__}


def git_state(path: Path = REPO) -> dict:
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


def check_commit(state: dict, when: str) -> None:
    if not state.get("commit") or state.get("clean") is not True:
        raise CheckFailed("commit", f"{when}: not a clean git checkout (commit "
                                    f"{state.get('commit')}, clean {state.get('clean')})")


def write_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.writing-{os.getpid()}-{threading.get_ident()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def csv_bytes(fields, rows) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(fields), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in fields})
    return buf.getvalue().encode()


def read_csv(path: Path) -> list:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, default=str) + "\n").encode()


def scrub(text: str, secrets) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


# the Fusion window of each place

def fusion_file(cube: str, planet: Path) -> Path:
    """The place's PF-SR file of 2018-01-01."""
    try:
        folder = config.cube_dir(cube, planet) / "PF-SR"
    except FileNotFoundError as e:
        raise CheckFailed("grid", str(e)) from None
    hits = []
    if folder.is_dir():
        for f in sorted(folder.iterdir()):
            m = DATE_RE.fullmatch(f.stem)
            if m and f.suffix.lower() in (".tif", ".tiff") and m.groups() == ("2018", "01", "01"):
                hits.append(f)
    if len(hits) != 1:
        raise CheckFailed("grid", f"{cube}: {len(hits)} PF-SR files of 2018-01-01 in {folder}")
    return hits[0]


def fusion_grid(place: Place, den_root: Path) -> Grid:
    path = fusion_file(place.cube, Path(den_root) / "planet")
    with rasterio.open(path) as s:
        t, crs, w, h = s.transform, s.crs, s.width, s.height
        bounds = tuple(s.bounds)
    problems = []
    if (w, h) != (config.TILE, config.TILE):
        problems.append(f"{w} x {h} pixels")
    if crs is None or crs.to_epsg() != place.epsg:
        problems.append(f"CRS {crs}, not EPSG:{place.epsg}")
    if t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
        problems.append(f"transform {tuple(t)[:6]} is not north-up")
    if problems:
        raise CheckFailed("grid", [f"{place.cube} {path.name}: {p}" for p in problems])
    left, bottom, right, top = bounds
    xs, ys = [left, right, right, left], [top, top, bottom, bottom]
    lon, lat = warp_points(crs, CRS.from_epsg(4326), xs, ys)
    bbox = transform_bounds(crs, CRS.from_epsg(4326), *bounds, densify_pts=21)
    return Grid(cube=place.cube, epsg=place.epsg, width=w, height=h,
                transform=tuple(t)[:6], bounds=bounds,
                corners=tuple(zip(lon, lat)), bbox=tuple(bbox),
                path=relative(path, den_root), sha256=sha256(path))


# the catalogue

def http_json(url: str, body=None, attempts: int = ATTEMPTS, wait: float = WAIT_S) -> dict:
    data = None if body is None else json.dumps(body).encode()
    headers = {"Accept": "application/geo+json, application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    for attempt in range(attempts):
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method="GET" if data is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
        time.sleep(wait * 3 ** attempt)
    raise RuntimeError("unreachable")


def search(url: str, grid: Grid, wait: float = WAIT_S) -> tuple:
    """Every item over the window, following next links; a POST link's body is merged into
    the request's. Returns the features, in the order served, and the number of pages."""
    first = {"collections": [COLLECTION], "bbox": list(grid.bbox),
             "datetime": f"{FIRST_DAY}T00:00:00Z/{LAST_DAY}T23:59:59Z", "limit": PAGE_LIMIT}
    req_url, body, features, seen = url, first, [], set()
    for page in range(1, MAX_PAGES + 1):
        key = (req_url, json.dumps(body, sort_keys=True))
        if key in seen:
            raise CheckFailed("catalogue", f"{grid.cube}: a next link repeats a request")
        seen.add(key)
        got = http_json(req_url, body, wait=wait)
        features += got.get("features", [])
        nxt = [x for x in got.get("links", []) if x.get("rel") == "next"]
        if not nxt:
            return features, page
        link = nxt[0]
        if str(link.get("method", "GET")).upper() == "POST":
            base = body if body is not None else first
            req_url, body = link["href"], {**base, **(link.get("body") or {})}
        else:
            req_url, body = link["href"], None
    raise CheckFailed("catalogue", f"{grid.cube}: more than {MAX_PAGES} pages")


def in_ring(x: float, y: float, ring) -> bool:
    inside, n = False, len(ring)
    for i in range(n):
        x1, y1 = ring[i][0], ring[i][1]
        x2, y2 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def holds(geometry: dict, points) -> bool:
    """Whether a GeoJSON Polygon or MultiPolygon holds every point."""
    kind, coords = (geometry or {}).get("type"), (geometry or {}).get("coordinates")
    if kind == "Polygon":
        polygons = [coords]
    elif kind == "MultiPolygon":
        polygons = coords
    else:
        raise ValueError(f"footprint of type {kind}")
    return all(any(in_ring(x, y, p[0]) and not any(in_ring(x, y, h) for h in p[1:])
                   for p in polygons) for x, y in points)


def utc_day(stamp: str) -> tuple:
    t = dt.datetime.fromisoformat(stamp.strip().replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    t = t.astimezone(dt.timezone.utc)
    return t.isoformat().replace("+00:00", "Z"), t.date()


def item_row(place: Place, grid: Grid, feature: dict) -> dict:
    props = feature.get("properties") or {}
    item_id = str(feature.get("id", ""))
    row = {k: "" for k in ITEM_FIELDS}
    row.update(cube=place.cube, place=place.name, item_id=item_id, kept=False)
    problems = []
    row["platform"] = str(props.get("platform") or "").lower()
    if not row["platform"]:
        problems.append("no platform")
    try:
        row["datetime"], day = utc_day(str(props.get("datetime") or props["start_datetime"]))
        row["day"] = day.isoformat()
    except (KeyError, ValueError) as e:
        problems.append(f"no datetime ({e})")
    m = TILE_RE.search(item_id)
    grid_code = str(props.get("grid:code") or "")
    row["tile"] = m.group(1) if m else grid_code.removeprefix("MGRS-")
    if not row["tile"]:
        problems.append("no tile")
    elif tile_epsg(row["tile"]) is None:
        problems.append(f"tile code {row['tile']}")
    m = BASELINE_RE.search(item_id)
    row["baseline"] = f"{m.group(1)[:2]}.{m.group(1)[2:]}" if m else ""
    stamps = STAMP_RE.findall(item_id)
    if len(stamps) >= 2:
        row["processed"] = stamps[-1]
    else:
        problems.append("no processing time in the item ID")
    asset = (feature.get("assets") or {}).get(ASSET) or {}
    row["href"] = str(asset.get("href") or "")
    if not row["href"]:
        problems.append(f"no {ASSET} asset")
    try:
        row["holds_window"] = holds(feature.get("geometry"), grid.corners)
    except (ValueError, TypeError, IndexError) as e:
        row["holds_window"] = False
        problems.append(f"footprint unreadable ({e})")
    if problems:
        row["error"] = "; ".join(problems)
    return row


def tile_epsg(tile: str) -> int | None:
    """The EPSG code of an MGRS tile's UTM zone: 326zz north of the equator, 327zz south."""
    m = MGRS_RE.fullmatch(tile or "")
    if m is None:
        return None
    return (32600 if m.group(2) >= "N" else 32700) + int(m.group(1))


def select(rows: list, epsg: dict) -> list:
    """One item per acquisition, among the items whose tile lies in the place's own UTM zone
    (epsg maps each cube to its EPSG code): of those whose footprint holds the window (all, if
    none does), the first tile by ID, then the latest processing time."""
    groups = collections.defaultdict(list)
    for r in rows:
        if r["error"]:
            r["reason"] = "not selectable"
            continue
        if tile_epsg(r["tile"]) != epsg[r["cube"]]:
            r["reason"] = "another UTM zone"
            continue
        if not FIRST_DAY.isoformat() <= r["day"] <= LAST_DAY.isoformat():
            r["reason"] = "outside the dates"
            continue
        groups[(r["cube"], r["platform"], r["day"])].append(r)
    for rs in groups.values():
        holding = [r for r in rs if r["holds_window"]]
        pool = holding or rs
        tile = min(r["tile"] for r in pool)
        best = max((r for r in pool if r["tile"] == tile),
                   key=lambda r: (r["processed"], r["item_id"]))
        best["kept"] = True
        for r in rs:
            if r is best:
                continue
            r["reason"] = ("footprint without the window" if holding and not r["holds_window"]
                           else "another tile first" if r["tile"] != tile
                           else "an earlier processing")
        if not best["baseline"].startswith("05."):
            best["error"] = f"baseline {best['baseline'] or 'unknown'}, not Collection 1 (05.xx)"
    return rows


def sort_key(r: dict) -> tuple:
    return (r["cube"], r["day"], r["platform"], r["tile"], r["processed"], r["item_id"])


# reading and storing the windows

def gdal_path(href: str) -> str:
    if href.startswith("s3://"):
        return "/vsis3/" + href[len("s3://"):]
    if href.startswith("file://"):
        return href[len("file://"):]
    if href.startswith("/"):
        return href
    raise ValueError(f"an href this script can't read: {href.split(':', 1)[0]}")


def pixel_window(t, bounds: tuple) -> tuple:
    """The window of a 20 m grid that covers the bounds: floor and ceil on the file's transform."""
    left, bottom, right, top = bounds
    c0 = math.floor((left - t.c) / t.a)
    c1 = math.ceil((right - t.c) / t.a)
    r0 = math.floor((t.f - top) / -t.e)
    r1 = math.ceil((t.f - bottom) / -t.e)
    return c0, r0, c1 - c0, r1 - r0


def grid_problems(epsg_found, t, want_epsg: int) -> list:
    out = []
    if epsg_found != want_epsg:
        out.append(f"CRS EPSG:{epsg_found}, not EPSG:{want_epsg}")
    if t.b != 0 or t.d != 0 or abs(t.a - SCL_PIXEL) > 1e-9 or abs(t.e + SCL_PIXEL) > 1e-9:
        out.append(f"transform {tuple(t)[:6]}, not 20 m north-up")
    return out


def read_window(path: str, grid: Grid) -> tuple:
    """The SCL window over the place, zeros where it reaches beyond the file."""
    with rasterio.open(path) as s:
        if s.count != 1 or s.dtypes[0] != "uint8":
            raise ValueError(f"{s.count} bands of {s.dtypes[0]}, not one of uint8")
        t = s.transform
        bad = grid_problems(s.crs.to_epsg() if s.crs else None, t, grid.epsg)
        if bad:
            raise ValueError("; ".join(bad))
        c0, r0, w, h = pixel_window(t, grid.bounds)
        out = np.zeros((h, w), np.uint8)
        rr0, rr1 = max(r0, 0), min(r0 + h, s.height)
        cc0, cc1 = max(c0, 0), min(c0 + w, s.width)
        if rr1 > rr0 and cc1 > cc0:
            out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = s.read(
                1, window=Window(cc0, rr0, cc1 - cc0, rr1 - rr0))
        wt = window_transform(Window(c0, r0, w, h), t)
    return out, wt


def geotiff_bytes(arr: np.ndarray, t, epsg: int) -> bytes:
    profile = {"driver": "GTiff", "width": arr.shape[1], "height": arr.shape[0], "count": 1,
               "dtype": "uint8", "crs": CRS.from_epsg(epsg), "transform": t,
               "compress": "deflate", "nodata": 0}
    with MemoryFile() as mem:
        with mem.open(**profile) as d:
            d.write(arr, 1)
        return mem.read()


def describe_stored(raw: bytes, want_epsg: int) -> dict:
    with MemoryFile(raw) as mem, mem.open() as s:
        if s.count != 1 or s.dtypes[0] != "uint8":
            raise ValueError(f"{s.count} bands of {s.dtypes[0]}, not one of uint8")
        bad = grid_problems(s.crs.to_epsg() if s.crs else None, s.transform, want_epsg)
        if bad:
            raise ValueError("; ".join(bad))
        return {"width": s.width, "height": s.height,
                "transform": " ".join(repr(v) for v in tuple(s.transform)[:6]),
                "crs": f"EPSG:{s.crs.to_epsg()}"}


def store_window(row: dict, grid: Grid, store: Path, secrets, attempts: int = ATTEMPTS,
                 wait: float = WAIT_S) -> str:
    """Read and store one kept item's window, or describe the stored one; returns 'read',
    'present' or 'failed', with the row filled in."""
    rel = f"scl/{row['cube']}/{row['item_id']}.tif"
    dest = Path(store) / rel
    row["path"] = rel
    try:
        if dest.exists():
            raw = dest.read_bytes()
            row.update(describe_stored(raw, grid.epsg), sha256=sha256_bytes(raw))
            return "present"
        src = gdal_path(row["href"])
        for attempt in range(attempts):
            try:
                with rasterio.Env(session=DummySession(), **GDAL_OPTIONS):
                    arr, wt = read_window(src, grid)
                break
            except (RasterioError, OSError):
                if attempt == attempts - 1:
                    raise
                time.sleep(wait * 3 ** attempt)
        raw = geotiff_bytes(arr, wt, grid.epsg)
        write_atomic(dest, raw)
        row.update(describe_stored(raw, grid.epsg), sha256=sha256_bytes(raw))
        return "read"
    except Exception as e:  # noqa: BLE001
        row["error"] = scrub(f"{type(e).__name__}: {e}", secrets)[:400]
        return "failed"


def use_keys(environ) -> tuple:
    missing = [v for v in KEY_VARS if not environ.get(v)]
    if missing:
        raise CheckFailed("keys", f"{' and '.join(missing)} not set in the environment")
    environ["AWS_ACCESS_KEY_ID"] = environ[KEY_VARS[0]]
    environ["AWS_SECRET_ACCESS_KEY"] = environ[KEY_VARS[1]]
    return environ[KEY_VARS[0]], environ[KEY_VARS[1]]


def fetch(places=PLACES, den_root: Path = config.DEN_HOME, store: Path = STORE,
          out: Path = OUT, url: str = STAC_URL, threads: int = THREADS, git=git_state,
          environ=os.environ, wait: float = WAIT_S, log=print) -> dict:
    """The catalogue search, the selection and the reads; writes items.csv and
    fetch_audit.json, failed items included."""
    t0 = time.time()
    state = git() if git else {"commit": None, "clean": None, "git": "not used"}
    if git:
        check_commit(state, "before the fetch")
    check_imported()
    code = code_hashes()
    secrets = use_keys(environ)
    grids = {p.cube: fusion_grid(p, den_root) for p in places}
    rows, per_place = [], {}
    for p in places:
        try:
            features, pages = search(url, grids[p.cube], wait=wait)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            raise CheckFailed("catalogue", f"{p.cube}: {type(e).__name__}: {e}") from None
        ids = [str(f.get("id", "")) for f in features]
        unique = {}
        for f in features:
            unique.setdefault(str(f.get("id", "")), f)
        rows += [item_row(p, grids[p.cube], f) for f in unique.values()]
        per_place[p.cube] = {"pages": pages, "features": len(ids),
                             "repeated_ids": len(ids) - len(unique)}
        log(f"{p.cube} {p.name}: {len(unique)} items in {pages} pages")
    select(rows, {p.cube: p.epsg for p in places})
    rows.sort(key=sort_key)
    work = [r for r in rows if r["kept"] and not r["error"]]
    outcome = collections.Counter()
    lock = threading.Lock()

    def one(r):
        got = store_window(r, grids[r["cube"]], store, secrets, wait=wait)
        with lock:
            outcome[got] += 1
            done = sum(outcome.values())
            if done % 50 == 0 or done == len(work):
                log(f"windows: {done} of {len(work)} ({dict(outcome)})")

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(one, work))
    failures = [r for r in rows if r["error"]]
    for p in places:
        kept = [r for r in rows if r["cube"] == p.cube and r["kept"]]
        per_place[p.cube].update(
            items=sum(r["cube"] == p.cube for r in rows), acquisitions=len(kept),
            failures=sum(r["cube"] == p.cube and bool(r["error"]) for r in rows),
            baselines=dict(sorted(collections.Counter(r["baseline"] for r in kept).items())),
            reasons=dict(sorted(collections.Counter(
                r["reason"] for r in rows if r["cube"] == p.cube and not r["kept"]).items())))
    items = csv_bytes(ITEM_FIELDS, rows)
    if any(s.encode() in items for s in secrets if len(s) >= 8):
        raise CheckFailed("keys", "a key would be written to items.csv")
    if git:
        after = git()
        check_commit(after, "before writing")
        if after["commit"] != state["commit"]:
            raise CheckFailed("commit", "the code changed during the fetch")
    if code_hashes() != code:
        raise CheckFailed("commit", "the code files changed during the fetch")
    audit = {
        "step": "fetch", "code": {**state, "files": code}, "software": versions(),
        "catalogue": {"url": url, "collection": COLLECTION, "asset": ASSET,
                      "dates": [FIRST_DAY.isoformat(), LAST_DAY.isoformat()],
                      "page_limit": PAGE_LIMIT},
        "reads": {"gdal_options": GDAL_OPTIONS, "threads": threads, "attempts": ATTEMPTS,
                  "outcome": dict(sorted(outcome.items()))},
        "grids": {c: g.record() for c, g in grids.items()},
        "places": per_place,
        "items": len(rows), "kept": sum(bool(r["kept"]) for r in rows),
        "failures": len(failures),
        "items_csv_sha256": sha256_bytes(items),
        "seconds": round(time.time() - t0, 1),
    }
    raw_audit = json_bytes(audit)
    if any(s.encode() in raw_audit for s in secrets if len(s) >= 8):
        raise CheckFailed("keys", "a key would be written to fetch_audit.json")
    write_atomic(Path(out) / "items.csv", items)
    write_atomic(Path(out) / "fetch_audit.json", raw_audit)
    log(f"{audit['kept']} acquisitions of {audit['items']} items, {len(failures)} failed "
        f"({audit['seconds']} s)")
    return audit


# the count

def millimetres(v: float) -> int:
    """A transform's value in whole millimetres; a value further than 0.1 mm from one stops."""
    n = round(v * 1000)
    if abs(v - n / 1000) > MM_TOLERANCE:
        raise CheckFailed("grid", f"{v!r} m is not a whole number of millimetres")
    return int(n)


def containing(grid: Grid, t, shape: tuple) -> tuple:
    """For each Fusion pixel, the row and column of the window's pixel containing its centre, and
    whether that pixel lies in the window. Exact: centres in half millimetres from the transforms
    in whole millimetres, so that a centre on an edge takes the pixel east and south of it."""
    a, _, c, _, e, f = grid.transform
    a, c, e, f = (millimetres(v) for v in (a, c, e, f))
    wa, wc, we, wf = (millimetres(v) for v in (t.a, t.c, t.e, t.f))
    if min(a, wa) <= 0 or max(e, we) >= 0:
        raise CheckFailed("grid", "a transform is not north-up")
    i = np.arange(grid.width, dtype=np.int64)
    j = np.arange(grid.height, dtype=np.int64)
    cols = (2 * c + (2 * i + 1) * a - 2 * wc) // (2 * wa)
    rows = (2 * wf - 2 * f - (2 * j + 1) * e) // (-2 * we)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    inside = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
    return np.where(inside, rr, 0), np.where(inside, cc, 0), inside


def classes_on_grid(arr: np.ndarray, t, grid: Grid, cache: dict) -> tuple:
    key = (tuple(t)[:6], arr.shape)
    if key not in cache:
        cache[key] = containing(grid, t, arr.shape)
    rr, cc, inside = cache[key]
    return np.where(inside, arr[rr, cc], 0).astype(np.uint8), int((~inside).sum())


def save_counts(path: Path, arrays: dict) -> bytes:
    """A deflated .npz whose entries carry a fixed date, so equal arrays give equal bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, a in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            with z.open(info, "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.ascontiguousarray(a), allow_pickle=False)
    raw = buf.getvalue()
    write_atomic(path, raw)
    return raw


def load_counts(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def quarter_slices():
    out = {"all": (slice(None), slice(None))}
    for q, (r, c) in config.QUADS.items():
        out[q] = (slice(r, r + config.HALF), slice(c, c + config.HALF))
    return out


def window_days(map_date: dt.date, n: int) -> tuple:
    """The days d with map_date - n <= d < map_date."""
    return map_date - dt.timedelta(days=n), map_date


def kept_rows(items: list, cube: str) -> list:
    kept = [r for r in items if r["cube"] == cube and r["kept"] == "True"]
    keys = [(r["platform"], r["day"]) for r in kept]
    if len(set(keys)) != len(keys):
        raise CheckFailed("items", f"{cube}: more than one kept item for an acquisition")
    return sorted(kept, key=lambda r: (r["day"], r["platform"], r["item_id"]))


def count(places=PLACES, den_root: Path = config.DEN_HOME, store: Path = STORE,
          out: Path = OUT, git=git_state, log=print) -> dict:
    """The count from the stored windows; writes windows.csv, counts.sha256 and
    count_audit.json, and the per-pixel counts to the store."""
    t0 = time.time()
    state = git() if git else {"commit": None, "clean": None, "git": "not used"}
    if git:
        check_commit(state, "before the count")
    check_imported()
    code = code_hashes()
    out, store = Path(out), Path(store)
    items_raw = (out / "items.csv").read_bytes()
    fetch_audit = json.loads((out / "fetch_audit.json").read_text())
    if sha256_bytes(items_raw) != fetch_audit.get("items_csv_sha256"):
        raise CheckFailed("items", "items.csv differs from the one fetch_audit.json records")
    items = list(csv.DictReader(io.StringIO(items_raw.decode())))
    failed = [r["item_id"] for r in items if r["error"]]
    if failed or fetch_audit.get("failures") != 0:
        raise CheckFailed("items", f"{len(failed)} failed items in items.csv; fetch again")
    quarters = quarter_slices()
    rows, digests, per_place = [], [], {}
    for p in places:
        grid = fusion_grid(p, den_root)
        if fetch_audit["grids"].get(p.cube) != json.loads(json.dumps(grid.record())):
            raise CheckFailed("grid", f"{p.cube}: the Fusion grid differs from the fetch's")
        kept = kept_rows(items, p.cube)
        cache, days, strict, broad = {}, [], [], []
        tallies = np.zeros(N_CLASSES, np.int64)
        outside = 0
        for r in kept:
            raw = (store / r["path"]).read_bytes()
            if not SHA_RE.fullmatch(r["sha256"]) or sha256_bytes(raw) != r["sha256"]:
                raise CheckFailed("store", f"{r['path']}: SHA-256 differs from items.csv")
            with MemoryFile(raw) as mem, mem.open() as s:
                arr, t = s.read(1), s.transform
                epsg = s.crs.to_epsg() if s.crs else None
                got = {"width": str(s.width), "height": str(s.height),
                       "transform": " ".join(repr(v) for v in tuple(t)[:6]),
                       "crs": f"EPSG:{epsg}"}
            want = {k: r[k] for k in got}
            if got != want or grid_problems(epsg, t, p.epsg):
                raise CheckFailed("store", f"{r['path']}: {got}, items.csv has {want}")
            if int(arr.max(initial=0)) >= N_CLASSES:
                raise CheckFailed("store", f"{r['path']}: class {int(arr.max())} beyond 11")
            cls, n_out = classes_on_grid(arr, t, grid, cache)
            outside += n_out
            tallies += np.bincount(cls.ravel(), minlength=N_CLASSES)
            days.append(dt.date.fromisoformat(r["day"]))
            strict.append(np.isin(cls, STRICT).astype(np.uint8))
            broad.append(np.isin(cls, BROAD).astype(np.uint8))
        arrays = {}
        for md in MAP_DATES:
            for n in WINDOWS:
                lo, hi = window_days(md, n)
                idx = [i for i, d in enumerate(days) if lo <= d < hi]
                if len(idx) > np.iinfo(np.uint8).max:
                    raise CheckFailed("count", f"{p.cube}: {len(idx)} acquisitions overflow uint8")
                cs = np.zeros((grid.height, grid.width), np.uint8)
                cb = np.zeros((grid.height, grid.width), np.uint8)
                for i in idx:
                    cs += strict[i]
                    cb += broad[i]
                arrays[f"{md}_{n}_strict"] = cs
                arrays[f"{md}_{n}_broad"] = cb
                for q in QUARTERS:
                    sl = quarters[q]
                    n_pix = int(cs[sl].size)
                    ns, nb = int((cs[sl] > 0).sum()), int((cb[sl] > 0).sum())
                    rows.append({"cube": p.cube, "place": p.name, "map_date": md.isoformat(),
                                 "window_days": n, "quarter": q, "acquisitions": len(idx),
                                 "n_pixels": n_pix, "n_clear_strict": ns, "n_clear_broad": nb,
                                 "share_clear_strict": repr(ns / n_pix),
                                 "share_clear_broad": repr(nb / n_pix)})
        rel = f"counts/{p.cube}.npz"
        digests.append((sha256_bytes(save_counts(store / rel, arrays)), rel))
        per_place[p.cube] = {
            "acquisitions": len(days), "outside_window_pixels": outside,
            "classes": {str(k): int(v) for k, v in enumerate(tallies)},
            "first_day": days[0].isoformat() if days else None,
            "last_day": days[-1].isoformat() if days else None}
        log(f"{p.cube} {p.name}: {len(days)} acquisitions counted")
    windows = csv_bytes(WINDOW_FIELDS, rows)
    sums = "".join(f"{h}  {n}\n" for h, n in digests).encode()
    if git:
        after = git()
        check_commit(after, "before writing")
        if after["commit"] != state["commit"]:
            raise CheckFailed("commit", "the code changed during the count")
    if code_hashes() != code:
        raise CheckFailed("commit", "the code files changed during the count")
    audit = {
        "step": "count", "code": {**state, "files": code}, "software": versions(),
        "rule": {"strict": list(STRICT), "broad": list(BROAD), "windows_days": list(WINDOWS),
                 "map_dates": [MAP_DATES[0].isoformat(), MAP_DATES[-1].isoformat()],
                 "window": "map_date - n <= day < map_date",
                 "pixel": "the 20 m pixel containing the Fusion pixel's centre, exact in whole "
                          "millimetres, a centre on an edge taking the pixel east and south of "
                          "it; class 0 outside the window"},
        "inputs": {"items_csv_sha256": sha256_bytes(items_raw),
                   "fetch_audit_sha256": sha256(out / "fetch_audit.json")},
        "places": per_place,
        "windows_csv_sha256": sha256_bytes(windows),
        "counts_sha256_sha256": sha256_bytes(sums),
        "seconds": round(time.time() - t0, 1),
    }
    write_atomic(out / "windows.csv", windows)
    write_atomic(out / "counts.sha256", sums)
    write_atomic(out / "count_audit.json", json_bytes(audit))
    log(f"{len(rows)} rows in windows.csv ({audit['seconds']} s)")
    return audit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("fetch", "count"))
    ap.add_argument("--store", type=Path, default=STORE)
    ap.add_argument("--without-git", action="store_true",
                    help="for a copy without git: record the code files' SHA-256 only")
    a = ap.parse_args(argv)
    git = None if a.without_git else git_state
    try:
        if a.step == "fetch":
            audit = fetch(store=a.store, git=git)
            if audit["failures"]:
                print(f"stopped: {audit['failures']} items failed; items.csv lists them")
                return 2
        else:
            count(store=a.store, git=git)
    except CheckFailed as e:
        print(f"stopped: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
