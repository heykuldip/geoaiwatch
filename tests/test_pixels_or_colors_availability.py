"""Offline tests of the count of clear Sentinel-2 views (s2_availability.py).

A mock STAC server stands in for CDSE's catalogue, and local GeoTIFFs for the SCL files: no
network beyond localhost, no keys, nothing written to the repository. The count is compared
with a reference that maps each Fusion pixel to the source file's own 20 m pixels.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import importlib
import io
import json
import math
import sys
import threading
import zipfile
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.crs import CRS  # noqa: E402
from rasterio.transform import Affine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "posts" / "2026-12-pixels-or-colors" / "scripts"
KEY, SECRET = "TESTKEYabcdefghij0123", "TESTSECRETzyxwvut98765432"

# two places: Fusion grids at 3 m, and the source files' 20 m grids around them
A = dict(cube="6466_3380_13", name="Renshou", epsg=32648, zone="48N",
         left=399_998.5, top=3_320_001.5, x0=397_960.0, y0=3_322_060.0, w=400, h=400)
B = dict(cube="6813_3313_13", name="Yangzhou", epsg=32650, zone="50N",
         left=700_001.0, top=3_590_003.0, x0=699_960.0, y0=3_590_060.0, w=300, h=300)
PARTIAL_W = 152      # a file ending at x = 401,000, inside A's window

PATTERNS = {
    "c4": lambda gx, gy: np.full(gx.shape, 4),
    "c5": lambda gx, gy: np.full(gx.shape, 5),
    "c6": lambda gx, gy: np.full(gx.shape, 6),
    "c7": lambda gx, gy: np.full(gx.shape, 7),
    "c9": lambda gx, gy: np.full(gx.shape, 9),
    "c10": lambda gx, gy: np.full(gx.shape, 10),
    "c11": lambda gx, gy: np.full(gx.shape, 11),
    "cols48": lambda gx, gy: np.where(gx % 2 == 0, 4, 8),
    "mixed": lambda gx, gy: (gx * 7 + gy * 3) % 12,
}


def item_id(sat, sensed, tile, processed, baseline="0500"):
    return f"{sat}_MSIL2A_{sensed}_N{baseline}_R061_T{tile}_{processed}"


# (key, place, id, platform, datetime, footprint kind, pattern, file kind)
ITEMS = [
    ("a1_early", A, item_id("S2A", "20171215T034101", "48RVU", "20230101T000000", "0510"),
     "Sentinel-2A", "2017-12-15T03:41:01.024Z", "holds", "c9", "full"),
    ("a1_late", A, item_id("S2A", "20171215T034101", "48RVU", "20230601T000000"),
     "sentinel-2a", "2017-12-15T03:41:01.024Z", "holds", "c4", "full"),
    ("a2", A, item_id("S2B", "20180120T034049", "48RVU", "20230102T000000"),
     "sentinel-2b", "2018-01-20T03:40:49Z", "holds", "c9", "full"),
    ("a3_ruu", A, item_id("S2A", "20180210T034021", "48RUU", "20230103T000000"),
     "sentinel-2a", "2018-02-10T03:40:21Z", "west", "c4", "full"),
    ("a3_rvu", A, item_id("S2A", "20180210T034021", "48RVU", "20230103T000000"),
     "sentinel-2a", "2018-02-10T03:40:21Z", "holds", "cols48", "full"),
    ("a4", A, item_id("S2B", "20180210T034529", "48RVU", "20230104T000000"),
     "sentinel-2b", "2018-02-10T03:45:29Z", "holds", "c7", "full"),
    ("a5_rvu", A, item_id("S2A", "20180301T034001", "48RVU", "20230105T000000"),
     "sentinel-2a", "2018-03-01T03:40:01Z", "holds", "c5", "full"),
    ("a5_rvv", A, item_id("S2A", "20180301T034001", "48RVV", "20230105T000000"),
     "sentinel-2a", "2018-03-01T03:40:01Z", "holds", "c10", "full"),
    ("a6_rvu", A, item_id("S2B", "20180331T034001", "48RVU", "20230106T000000"),
     "sentinel-2b", "2018-03-31T03:40:01Z", "west", "c10", "full"),
    ("a6_ruu", A, item_id("S2B", "20180331T034001", "48RUU", "20230106T000000"),
     "sentinel-2b", "2018-03-31T03:40:01Z", "west", "c6", "partial"),
    ("a7", A, item_id("S2B", "20171003T034001", "48RVU", "20230107T000000"),
     "sentinel-2b", "2017-10-03T03:40:01Z", "holds", "c11", "full"),
    ("a8", A, item_id("S2B", "20171002T034001", "48RVU", "20230108T000000"),
     "sentinel-2b", "2017-10-02T03:40:01Z", "holds", "c4", "full"),
    ("a9", A, item_id("S2A", "20190615T034001", "48RVU", "20230109T000000"),
     "sentinel-2a", "2019-06-14T23:59:59-04:00", "holds", "mixed", "full"),
    # tiles on other UTM zones, not read: one sorts before 48RVU on a2's acquisition, as CDSE's
    # catalogue returned 01MAV at the four places; one is alone on its day
    ("a10", A, item_id("S2B", "20180120T222601", "01MAV", "20230111T000000"),
     "sentinel-2b", "2018-01-20T22:26:01Z", "holds", "c4", "none"),
    ("a11", A, item_id("S2A", "20180505T034001", "47RQP", "20230112T000000"),
     "sentinel-2a", "2018-05-05T03:40:01Z", "holds", "c4", "none"),
    ("b1", B, item_id("S2A", "20180615T023001", "50SQA", "20230110T000000"),
     "sentinel-2a", "2018-06-15T02:30:01Z", "holds", "c4", "full"),
]
KEPT = {"a1_late", "a2", "a3_rvu", "a4", "a5_rvu", "a6_ruu", "a7", "a9", "b1"}
REASONS = {"a1_early": "an earlier processing", "a3_ruu": "footprint without the window",
           "a5_rvv": "another tile first", "a6_rvu": "another tile first",
           "a8": "outside the dates", "a10": "another UTM zone", "a11": "another UTM zone"}


@pytest.fixture(scope="module")
def S():
    for p in (str(ROOT / "src"), str(SCRIPTS)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module("s2_availability")


def write_tif(path: Path, arr: np.ndarray, x0: float, y0: float, epsg: int, px: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                       count=1, dtype="uint8", crs=CRS.from_epsg(epsg),
                       transform=Affine(px, 0, x0, 0, -px, y0), compress="deflate") as d:
        d.write(arr.astype(np.uint8), 1)


def place_of(S, p):
    return S.Place(p["cube"], p["name"], p["epsg"])


def file_width(kind, p):
    return PARTIAL_W if kind == "partial" else p["w"]


def source_array(pattern, kind, p):
    gy, gx = np.mgrid[0:p["h"], 0:file_width(kind, p)]
    return PATTERNS[pattern](gx, gy).astype(np.uint8)


def footprint(grid, kind):
    w, s, e, n = grid.bbox
    if kind == "west":
        e = (w + e) / 2
    ring = [[w - 0.05, s - 0.05], [e if kind == "west" else e + 0.05, s - 0.05],
            [e if kind == "west" else e + 0.05, n + 0.05], [w - 0.05, n + 0.05],
            [w - 0.05, s - 0.05]]
    return {"type": "Polygon", "coordinates": [ring]}


class Catalogue:
    """Serves each place's features three at a time: page 2 by a POST link whose body is a
    token to merge, page 3 by a GET link, later pages by POST links again."""

    def __init__(self, features: dict, grids: dict, page: int = 3):
        self.features, self.grids, self.page = features, grids, page
        self.requests = []

    def cube_for(self, bbox):
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        return min(self.grids, key=lambda c: abs(sum(self.grids[c].bbox[0::2]) / 2 - cx)
                   + abs(sum(self.grids[c].bbox[1::2]) / 2 - cy))

    def page_of(self, cube, i, base):
        feats = self.features[cube]
        out = {"type": "FeatureCollection",
               "features": feats[i * self.page:(i + 1) * self.page], "links": []}
        if (i + 1) * self.page < len(feats):
            if i == 1:
                out["links"].append({"rel": "next", "method": "GET",
                                     "href": f"{base}/search?cube={cube}&page=2"})
            else:
                out["links"].append({"rel": "next", "method": "POST", "href": f"{base}/search",
                                     "body": {"token": str(i + 1)}})
        return out


def serve(cat: Catalogue):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, obj):
            raw = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/geo+json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            cat.requests.append(("POST", self.path, body))
            self.send(cat.page_of(cat.cube_for(body["bbox"]), int(body.get("token", 0)),
                                  base))

        def do_GET(self):
            q = parse_qs(urlparse(self.path).query)
            cat.requests.append(("GET", self.path, None))
            self.send(cat.page_of(q["cube"][0], int(q["page"][0]), base))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, base


@pytest.fixture
def world(S, tmp_path, monkeypatch):
    for v in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(v, "127.0.0.1,localhost")
    den, s2 = tmp_path / "den", tmp_path / "s2"
    for p in (A, B):
        write_tif(den / "planet" / p["zone"] / p["cube"] / "PF-SR" / "2018-01-01.tif",
                  np.zeros((1024, 1024), np.uint8), p["left"], p["top"], p["epsg"], 3.0)
    places = (place_of(S, A), place_of(S, B))
    grids = {pl.cube: S.fusion_grid(pl, den) for pl in places}
    feats, files = {A["cube"]: [], B["cube"]: []}, {}
    for key, p, iid, platform, when, fp, pattern, kind in ITEMS:
        path = s2 / f"{key}.tif"
        if kind != "none":
            write_tif(path, source_array(pattern, kind, p), p["x0"], p["y0"], p["epsg"], 20.0)
        files[key] = path
        feats[p["cube"]].append({"type": "Feature", "id": iid,
                                 "geometry": footprint(grids[p["cube"]], fp),
                                 "properties": {"datetime": when, "platform": platform},
                                 "assets": {"SCL_20m": {"href": str(path)}}})
    cat = Catalogue(feats, grids)
    server, base = serve(cat)
    ns = SimpleNamespace(S=S, den=den, store=tmp_path / "store", out=tmp_path / "out",
                         url=f"{base}/search", cat=cat, places=places, grids=grids,
                         files=files, feats=feats, environ={"CDSE_S3_KEY": KEY,
                                                            "CDSE_S3_SECRET": SECRET})
    ns.fetch = lambda **kw: S.fetch(**{**dict(places=places, den_root=den, store=ns.store,
                                               out=ns.out, url=ns.url, git=None,
                                               environ=dict(ns.environ), wait=0.0,
                                               log=lambda *a: None), **kw})
    ns.count = lambda **kw: S.count(**{**dict(places=places, den_root=den, store=ns.store,
                                               out=ns.out, git=None, log=lambda *a: None),
                                        **kw})
    yield ns
    server.shutdown()


def rows_of(path: Path) -> list:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def key_of(iid: str) -> str:
    return next(k for k, _, i, *_ in ITEMS if i == iid)


# the reference: each Fusion pixel's class from the source file's own 20 m grid

def reference_classes(key: str) -> np.ndarray:
    _, p, _, _, _, _, pattern, kind = next(x for x in ITEMS if x[0] == key)
    j = np.arange(1024)
    xc = p["left"] + (j + 0.5) * 3.0
    yc = p["top"] - (j + 0.5) * 3.0
    gx = np.floor((xc - p["x0"]) / 20.0).astype(int)
    gy = np.floor((p["y0"] - yc) / 20.0).astype(int)
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    inside = (GX >= 0) & (GX < file_width(kind, p)) & (GY >= 0) & (GY < p["h"])
    return np.where(inside, PATTERNS[pattern](GX, GY), 0).astype(np.uint8)


def reference_day(key: str) -> dt.date:
    when = next(x for x in ITEMS if x[0] == key)[4]
    t = dt.datetime.fromisoformat(when.replace("Z", "+00:00"))
    return t.astimezone(dt.timezone.utc).date()


def reference_counts(cube: str, map_date: dt.date, n: int) -> tuple:
    keys = [k for k in KEPT if next(x for x in ITEMS if x[0] == k)[1]["cube"] == cube
            and map_date - dt.timedelta(days=n) <= reference_day(k) < map_date]
    strict = sum((np.isin(reference_classes(k), (4, 5, 6)).astype(int) for k in keys),
                 np.zeros((1024, 1024), int))
    broad = sum((np.isin(reference_classes(k), (2, 4, 5, 6, 7, 11)).astype(int) for k in keys),
                np.zeros((1024, 1024), int))
    return len(keys), strict, broad


# the catalogue and the selection

def test_fetch_keeps_one_item_per_acquisition(world):
    audit = world.fetch()
    rows = rows_of(world.out / "items.csv")
    assert audit["failures"] == 0 and len(rows) == len(ITEMS)
    kept = {key_of(r["item_id"]) for r in rows if r["kept"] == "True"}
    assert kept == KEPT
    reasons = {key_of(r["item_id"]): r["reason"] for r in rows if r["kept"] == "False"}
    assert reasons == REASONS
    a1 = [r for r in rows if key_of(r["item_id"]) in ("a1_early", "a1_late")]
    assert {r["platform"] for r in a1} == {"sentinel-2a"}
    assert all(r["path"] and len(r["sha256"]) == 64 for r in rows if r["kept"] == "True")
    assert all(not r["path"] for r in rows if r["kept"] == "False")
    a9 = next(r for r in rows if key_of(r["item_id"]) == "a9")
    assert a9["day"] == "2019-06-15" and a9["datetime"] == "2019-06-15T03:59:59Z"
    assert audit["places"][A["cube"]]["acquisitions"] == 8
    assert audit["places"][B["cube"]]["acquisitions"] == 1


def test_fetch_follows_every_next_link_and_merges_post_bodies(world):
    world.fetch()
    reqs = [r for r in world.cat.requests
            if r[0] == "GET" or world.cat.cube_for(r[2]["bbox"]) == A["cube"]]
    reqs = [r for r in reqs if r[0] == "POST" or f"cube={A['cube']}" in r[1]]
    assert [r[0] for r in reqs] == ["POST", "POST", "GET", "POST", "POST"]
    first = reqs[0][2]
    assert first["collections"] == ["sentinel-2-l2a"] and "token" not in first
    assert first["datetime"] == "2017-10-03T00:00:00Z/2019-11-30T23:59:59Z"
    for _, _, body in reqs[1:2] + reqs[3:]:
        assert {k: v for k, v in body.items() if k != "token"} == first
    assert [r[2]["token"] for r in reqs if r[2] and "token" in r[2]] == ["1", "3", "4"]
    rows = rows_of(world.out / "items.csv")
    assert sum(r["cube"] == A["cube"] for r in rows) == 15


def test_a_repeating_next_link_stops_the_search(world, S):
    def page(cube, i, base):
        return {"features": [], "links": [{"rel": "next", "method": "POST",
                                           "href": world.url, "body": {"token": "1"}}]}
    world.cat.page_of = page
    with pytest.raises(S.CheckFailed, match="catalogue"):
        world.fetch()


def test_footprints(S):
    square = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    hole = [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]]
    poly = {"type": "Polygon", "coordinates": [square, hole]}
    assert S.holds(poly, [(1, 1), (9, 9)])
    assert not S.holds(poly, [(1, 1), (5, 5)])
    multi = {"type": "MultiPolygon",
             "coordinates": [[square], [[[20, 0], [30, 0], [30, 10], [20, 0]]]]}
    assert S.holds(multi, [(1, 1), (29, 5)]) and not S.holds(multi, [(1, 1), (15, 5)])
    with pytest.raises(ValueError):
        S.holds({"type": "Point", "coordinates": [0, 0]}, [(0, 0)])


# the reads and the store

def test_stored_windows_cover_the_place_and_match_the_source(world, S):
    world.fetch()
    for r in rows_of(world.out / "items.csv"):
        if r["kept"] != "True":
            continue
        key = key_of(r["item_id"])
        p = next(x for x in ITEMS if x[0] == key)[1]
        with rasterio.open(world.store / r["path"]) as s:
            arr, t = s.read(1), s.transform
            assert s.crs.to_epsg() == p["epsg"] and s.profile["compress"] == "deflate"
        g = world.grids[p["cube"]]
        assert t.c <= g.bounds[0] < t.c + 20 and t.f >= g.bounds[3] > t.f - 20
        assert t.c + 20 * arr.shape[1] >= g.bounds[2] > t.c + 20 * (arr.shape[1] - 1)
        assert t.f - 20 * arr.shape[0] <= g.bounds[1] < t.f - 20 * (arr.shape[0] - 1)
        c0, r0 = round((t.c - p["x0"]) / 20), round((p["y0"] - t.f) / 20)
        _, _, _, _, _, _, pattern, kind = next(x for x in ITEMS if x[0] == key)
        src = source_array(pattern, kind, p)
        want = np.zeros_like(arr)
        width = min(arr.shape[1], src.shape[1] - c0)
        want[:, :width] = src[r0:r0 + arr.shape[0], c0:c0 + width]
        assert np.array_equal(arr, want), key
        assert r["sha256"] == hashlib.sha256((world.store / r["path"]).read_bytes()).hexdigest()


def test_a_second_fetch_reads_nothing_and_writes_the_same_table(world, S, monkeypatch):
    world.fetch()
    first = (world.out / "items.csv").read_bytes()

    def no_read(*a, **k):
        raise AssertionError("read again")
    monkeypatch.setattr(S, "read_window", no_read)
    audit = world.fetch()
    assert audit["reads"]["outcome"] == {"present": len(KEPT)}
    assert (world.out / "items.csv").read_bytes() == first


def test_stored_bytes_depend_on_the_arrays_alone(world):
    world.fetch()
    one = {r["item_id"]: r["sha256"] for r in rows_of(world.out / "items.csv")}
    world.fetch(store=world.out.parent / "store2", out=world.out.parent / "out2")
    two = {r["item_id"]: r["sha256"] for r in rows_of(world.out.parent / "out2" / "items.csv")}
    assert one == two


def test_a_failed_read_is_listed_and_the_count_refuses(world, S):
    world.files["a2"].unlink()
    audit = world.fetch()
    rows = rows_of(world.out / "items.csv")
    bad = [r for r in rows if r["error"]]
    assert audit["failures"] == 1 and [key_of(r["item_id"]) for r in bad] == ["a2"]
    assert bad[0]["kept"] == "True" and not bad[0]["sha256"]
    with pytest.raises(S.CheckFailed, match="items"):
        world.count()


def test_a_file_on_another_grid_fails(world):
    _, p, *_ = next(x for x in ITEMS if x[0] == "a4")
    write_tif(world.files["a4"], np.full((p["h"], p["w"]), 7, np.uint8), p["x0"], p["y0"],
              32647, 20.0)
    world.fetch()
    bad = {key_of(r["item_id"]): r["error"] for r in rows_of(world.out / "items.csv")
           if r["error"]}
    assert list(bad) == ["a4"] and "EPSG:32647" in bad["a4"]


def test_an_acquisition_only_at_an_old_baseline_fails(world):
    f = world.feats[A["cube"]][2]
    f["id"] = f["id"].replace("_N0500_", "_N0212_")
    audit = world.fetch()
    bad = [r for r in rows_of(world.out / "items.csv") if r["error"]]
    assert audit["failures"] == 1 and "02.12" in bad[0]["error"] and not bad[0]["path"]


def test_an_unreadable_item_is_a_failure(world):
    world.feats[A["cube"]][3]["properties"] = {"platform": "sentinel-2a"}
    world.feats[A["cube"]][4]["assets"] = {}
    audit = world.fetch()
    bad = {key_of(r["item_id"]): r["error"] for r in rows_of(world.out / "items.csv")
           if r["error"]}
    assert audit["failures"] == 2
    assert "no datetime" in bad["a3_ruu"] and "no SCL_20m asset" in bad["a3_rvu"]


def test_the_keys_come_from_the_environment_and_are_not_written(world, S):
    with pytest.raises(S.CheckFailed, match="CDSE_S3_SECRET"):
        world.fetch(environ={"CDSE_S3_KEY": KEY})
    env = dict(world.environ)
    world.fetch(environ=env)
    assert env["AWS_ACCESS_KEY_ID"] == KEY and env["AWS_SECRET_ACCESS_KEY"] == SECRET
    world.count()
    for f in list(world.out.rglob("*")) + list(world.store.rglob("*")):
        if f.is_file():
            raw = f.read_bytes()
            assert KEY.encode() not in raw and SECRET.encode() not in raw, f


def test_a_read_error_message_is_scrubbed_of_the_keys(world, S, monkeypatch):
    def leaky(path, grid):
        raise OSError(f"denied for {KEY} with {SECRET}")
    monkeypatch.setattr(S, "read_window", leaky)
    world.fetch()
    raw = (world.out / "items.csv").read_bytes()
    assert b"denied for *** with ***" in raw and KEY.encode() not in raw


def test_tile_zones(S):
    assert [S.tile_epsg(t) for t in ("48RVU", "50SQA", "52SDF", "01MAV", "47RQP")] == \
        [32648, 32650, 32652, 32701, 32647]
    assert S.tile_epsg("48IVU") is None and S.tile_epsg("4RVU") is None


def test_an_item_on_another_zone_is_not_a_candidate(world, S):
    audit = world.fetch()
    rows = {key_of(r["item_id"]): r for r in rows_of(world.out / "items.csv")}
    assert audit["failures"] == 0
    assert rows["a10"]["kept"] == "False" and not rows["a10"]["path"]
    assert rows["a2"]["kept"] == "True" and rows["a2"]["day"] == rows["a10"]["day"]
    assert audit["places"][A["cube"]]["reasons"]["another UTM zone"] == 2


def test_hrefs(S):
    assert S.gdal_path("s3://eodata/Sentinel-2/x.jp2") == "/vsis3/eodata/Sentinel-2/x.jp2"
    assert S.gdal_path("/data/x.tif") == "/data/x.tif"
    with pytest.raises(ValueError):
        S.gdal_path("https://zipper.dataspace.copernicus.eu/x")


def test_git_must_be_clean(world, S):
    with pytest.raises(S.CheckFailed, match="commit"):
        world.fetch(git=lambda: {"commit": "a" * 40, "clean": False})
    with pytest.raises(S.CheckFailed, match="commit"):
        world.fetch(git=lambda: {"commit": None, "clean": None})


# the count

def test_the_count_matches_the_reference(world, S):
    world.fetch()
    audit = world.count()
    rows = rows_of(world.out / "windows.csv")
    assert len(rows) == 2 * 24 * 3 * 5
    store = {c: S.load_counts(world.store / "counts" / f"{c}.npz") for c in world.grids}
    quarters = {"all": np.s_[:, :], "NW": np.s_[:512, :512], "NE": np.s_[:512, 512:],
                "SW": np.s_[512:, :512], "SE": np.s_[512:, 512:]}
    checked = 0
    for md in S.MAP_DATES:
        for n in (30, 60, 90):
            for cube in world.grids:
                acq, strict, broad = reference_counts(cube, md, n)
                assert np.array_equal(store[cube][f"{md}_{n}_strict"], strict)
                assert np.array_equal(store[cube][f"{md}_{n}_broad"], broad)
                for q in ("all", "NW", "NE", "SW", "SE"):
                    r = next(x for x in rows if x["cube"] == cube and x["quarter"] == q
                             and x["map_date"] == md.isoformat()
                             and x["window_days"] == str(n))
                    sl = quarters[q]
                    want = (acq, strict[sl].size, int((strict[sl] > 0).sum()),
                            int((broad[sl] > 0).sum()))
                    got = (int(r["acquisitions"]), int(r["n_pixels"]),
                           int(r["n_clear_strict"]), int(r["n_clear_broad"]))
                    assert got == want, (cube, md, n, q)
                    assert float(r["share_clear_strict"]) == want[2] / want[1]
                    assert float(r["share_clear_broad"]) == want[3] / want[1]
                    checked += 1
    assert checked == len(rows)
    assert audit["places"][A["cube"]]["acquisitions"] == 8
    sums = (world.out / "counts.sha256").read_text().splitlines()
    for line in sums:
        h, rel = line.split("  ")
        assert hashlib.sha256((world.store / rel).read_bytes()).hexdigest() == h


def test_window_edges_and_the_centre_rule(world, S):
    world.fetch()
    world.count()
    rows = rows_of(world.out / "windows.csv")

    def acq(md, n):
        return next(int(r["acquisitions"]) for r in rows if r["cube"] == A["cube"]
                    and r["map_date"] == md and r["window_days"] == str(n)
                    and r["quarter"] == "all")
    assert acq("2018-01-01", 90) == 2           # 2017-10-03 and 2017-12-15
    assert acq("2018-03-01", 30) == 2           # 2018-02-10 twice; 2018-03-01 left out
    assert acq("2018-04-01", 30) == 1           # 2018-03-31 in; 2018-03-01 out
    assert acq("2018-04-01", 60) == 4
    counts = S.load_counts(world.store / "counts" / f"{A['cube']}.npz")
    strict = counts["2018-03-01_30_strict"]
    # pixel (0, 0)'s centre lies on a 20 m corner, at column 102 and row 103 of the source
    # file: it takes the pixel to its east and south, an even column, class 4
    assert strict[0, 0] == 1 and strict[0, 6] == 1 and strict[0, 7] == 0
    broad = counts["2018-03-01_30_broad"]
    assert broad[0, 7] == 1 and broad[0, 0] == 2
    partial = counts["2018-04-01_30_strict"]
    assert partial[:, :int((401_000 - A["left"]) // 3)].all() and not partial[:, -1].any()


def test_the_count_checks_the_store_and_the_table(world, S):
    world.fetch()
    row = next(r for r in rows_of(world.out / "items.csv") if r["kept"] == "True")
    target = world.store / row["path"]
    good = target.read_bytes()
    with rasterio.open(target, "r+") as d:
        d.write(np.full((d.height, d.width), 9, np.uint8), 1)
    with pytest.raises(S.CheckFailed, match="store"):
        world.count()
    target.write_bytes(good)
    items = world.out / "items.csv"
    items.write_bytes(items.read_bytes().replace(b"sentinel-2a", b"sentinel-2c", 1))
    with pytest.raises(S.CheckFailed, match="items"):
        world.count()


def test_the_count_refuses_a_grid_other_than_the_fetch_s(world, S):
    world.fetch()
    audit = json.loads((world.out / "fetch_audit.json").read_text())
    audit["grids"][A["cube"]]["transform"][2] += 3.0
    (world.out / "fetch_audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    with pytest.raises(S.CheckFailed, match="grid"):
        world.count()


def test_counts_files_depend_on_the_arrays_alone(S, tmp_path):
    arrays = {"x": np.arange(12, dtype=np.uint8).reshape(3, 4)}
    one = S.save_counts(tmp_path / "a.npz", arrays)
    two = S.save_counts(tmp_path / "b.npz", arrays)
    assert one == two
    assert np.array_equal(S.load_counts(tmp_path / "a.npz")["x"], arrays["x"])
    with zipfile.ZipFile(io.BytesIO(one)) as z:
        assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in z.infolist())


def test_main_exits_2_on_failures(S, monkeypatch):
    monkeypatch.setattr(S, "fetch", lambda **k: {"failures": 3})
    assert S.main(["fetch", "--without-git"]) == 2
    monkeypatch.setattr(S, "fetch", lambda **k: {"failures": 0})
    assert S.main(["fetch", "--without-git"]) == 0

    def stop(**k):
        raise S.CheckFailed("keys", "CDSE_S3_KEY not set in the environment")
    monkeypatch.setattr(S, "count", stop)
    assert S.main(["count", "--without-git"]) == 2


def test_a_pixel_outside_the_window_is_class_0(S, tmp_path):
    grid = S.Grid(cube="x", epsg=32648, width=1024, height=1024,
                  transform=(3.0, 0.0, 1000.0, 0.0, -3.0, 5000.0), bounds=(), corners=(),
                  bbox=(), path="", sha256="")
    t = Affine(20.0, 0.0, 1000.0, 0.0, -20.0, 5000.0)
    arr = np.full((200, 100), 4, np.uint8)          # 4,000 m tall, 2,000 m wide
    cls, outside = S.classes_on_grid(arr, t, grid, {})
    # column 666's centre is at x 2,999.5, inside; column 667's at 3,002.5, outside
    assert (cls[:, :667] == 4).all() and (cls[:, 667:] == 0).all()
    assert outside == 1024 * (1024 - 667)


# the centre rule on the four places' Fusion grids, as fetch_audit.json records their origins,
# rounding error included; centres on a 10 m and a 20 m edge, as (columns, rows)
FUSION_ORIGINS = {
    "Renshou": (418_618.4999999923, 3_317_725.4999999986),
    "Fengcheng": (377_968.49999993446, 3_105_169.499999993),
    "Yangzhou": (725_980.500001167, 3_598_654.499999309),
    "Andong": (478_927.50000000134, 4_045_951.500000001),
}
ON_EDGES = {
    "Renshou": {10: (103, 102), 20: (52, 51)},
    "Fengcheng": {10: (103, 102), 20: (51, 51)},
    "Yangzhou": {10: (102, 103), 20: (51, 51)},
    "Andong": {10: (102, 103), 20: (51, 51)},
}


def grid_at(S, left, top, n=1024):
    return S.Grid(cube="x", epsg=32650, width=n, height=n,
                  transform=(3.0, 0.0, left, 0.0, -3.0, top), bounds=(), corners=(), bbox=(),
                  path="", sha256="")


def exact_indices(left, top, wc, wf, s, n=1024):
    """Each centre's row and column by rational arithmetic, from the origin rounded to the
    millimetre, and how many columns and rows have their centres on an edge."""
    x0, y0 = Fraction(round(left * 1000), 1000), Fraction(round(top * 1000), 1000)
    xs = [x0 + (k + Fraction(1, 2)) * 3 for k in range(n)]
    ys = [y0 - (k + Fraction(1, 2)) * 3 for k in range(n)]
    rows = np.array([math.floor((wf - y) / s) for y in ys])
    cols = np.array([math.floor((x - wc) / s) for x in xs])
    on = (sum((x - wc) % s == 0 for x in xs), sum((wf - y) % s == 0 for y in ys))
    return rows, cols, on


@pytest.mark.parametrize("name", sorted(FUSION_ORIGINS))
@pytest.mark.parametrize("s", [10, 20])
def test_the_centre_rule_is_exact_on_the_four_places_grids(S, name, s):
    left, top = FUSION_ORIGINS[name]
    wc, wf = math.floor(left / s) * s, math.ceil(top / s) * s     # on Sentinel-2's lattice
    shape = (math.ceil((wf - top + 3072) / s) + 1, math.ceil((left + 3072 - wc) / s) + 1)
    t = Affine(float(s), 0.0, float(wc), 0.0, -float(s), float(wf))
    rr, cc, inside = S.containing(grid_at(S, left, top), t, shape)
    rows, cols, on = exact_indices(left, top, wc, wf, s)
    assert inside.all()
    assert np.array_equal(rr[:, 0], rows) and np.array_equal(cc[0, :], cols)
    assert on == ON_EDGES[name][s]


def test_a_centre_on_an_edge_takes_the_pixel_east_and_south(S):
    # an origin just under half a metre in x and just over in y, by rounding error, as Renshou's
    # x and Andong's y are; pixel (0, 0)'s centre lies on a 20 m corner
    left, top = 399_998.4999999923, 3_320_001.5000000014
    t = Affine(20.0, 0.0, 397_960.0, 0.0, -20.0, 3_322_060.0)
    xc, yc = left + 1.5, top - 1.5
    assert math.floor((xc - t.c) / t.a) == 101 and math.floor((yc - t.f) / t.e) == 102
    rr, cc, _ = S.containing(grid_at(S, left, top), t, (200, 200))
    assert (rr[0, 0], cc[0, 0]) == (103, 102)
    arr = np.tile(np.where(np.arange(200) % 2 == 0, 4, 8).astype(np.uint8), (200, 1))
    cls, _ = S.classes_on_grid(arr, t, grid_at(S, left, top), {})
    assert cls[0, 0] == 4 and cls[0, 1] == 4 and cls[0, 7] == 8


def test_a_transform_off_the_millimetre_stops(S):
    t = Affine(20.0, 0.0, 397_960.0, 0.0, -20.0, 3_322_060.0)
    with pytest.raises(S.CheckFailed, match="millimetres"):
        S.containing(grid_at(S, 399_998.4996, 3_320_001.5, 4), t, (10, 10))
    with pytest.raises(S.CheckFailed, match="north-up"):
        S.containing(grid_at(S, 399_998.5, 3_320_001.5, 4), Affine(20.0, 0.0, 397_960.0, 0.0,
                                                                    20.0, 3_322_060.0), (10, 10))


def test_the_count_refuses_two_kept_items_for_an_acquisition(world, S):
    world.fetch()
    items = world.out / "items.csv"
    rows = rows_of(items)
    early = next(r for r in rows if key_of(r["item_id"]) == "a1_early")
    late = next(r for r in rows if key_of(r["item_id"]) == "a1_late")
    early.update(kept="True", path=late["path"], sha256=late["sha256"], width=late["width"],
                 height=late["height"], transform=late["transform"], crs=late["crs"])
    raw = S.csv_bytes(S.ITEM_FIELDS, rows)
    items.write_bytes(raw)
    audit = json.loads((world.out / "fetch_audit.json").read_text())
    audit["items_csv_sha256"] = hashlib.sha256(raw).hexdigest()
    (world.out / "fetch_audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    with pytest.raises(S.CheckFailed, match="more than one kept item"):
        world.count()


def test_the_shared_code_run_is_the_code_hashed(world, S, monkeypatch, tmp_path):
    other = tmp_path / "config.py"
    other.write_text(Path(S.config.__file__).read_text() + "# changed\n")
    monkeypatch.setattr(S.config, "__file__", str(other))
    with pytest.raises(S.CheckFailed, match="geoaiwatch.config imported from"):
        world.fetch()
    with pytest.raises(S.CheckFailed, match="code"):
        world.count()


def test_a_missing_place_stops_the_fetch(world, S):
    with pytest.raises(S.CheckFailed, match="grid"):
        world.fetch(places=world.places + (S.Place("6730_3430_13", "Fengcheng", 32650),))
