"""Offline tests of the fetch of Sentinel-2 band windows and metadata (pixels_or_colors_fetch.py).

Local GeoTIFFs laid out as SAFE folders stand in for CDSE's files, with product metadata shaped as
MTD_MSIL2A.xml is; items.csv and the count's audits are built with the count's own functions. No
network, no keys, nothing written to the repository.
"""
from __future__ import annotations

import csv
import datetime as dt
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.crs import CRS  # noqa: E402
from rasterio.transform import Affine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "posts" / "2026-12-pixels-or-colors" / "scripts"
KEY, SECRET = "TESTKEYabcdefghij0123", "TESTSECRETzyxwvut98765432"
CUBE, EPSG, ZONE = "6466_3380_13", 32648, "48N"
LEFT, TOP = 399_998.5, 3_320_001.5           # Fusion's origin, on half metres
X0, Y0 = 397_960.0, 3_322_060.0               # the source files' origin, on 20 m
TILE = "48RVU"


@pytest.fixture(scope="module")
def F():
    for p in (str(ROOT / "src"), str(SCRIPTS)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return importlib.import_module("pixels_or_colors_fetch")


def item_id(sat, sensed, baseline="0500", processed="20230101T000000"):
    return f"{sat}_MSIL2A_{sensed}_N{baseline}_R061_T{TILE}_{processed}"


# key, platform, sensed, SCL class, partial files
ITEMS = [("clear", "sentinel-2a", "20180110T034101", 4, False),
         ("cloud", "sentinel-2b", "20180112T034101", 9, False),
         ("edge", "sentinel-2a", "20180201T034101", 5, True)]


def write_tif(path: Path, arr: np.ndarray, px: float, dtype: str, x0=X0, y0=Y0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                       count=1, dtype=dtype, crs=CRS.from_epsg(EPSG),
                       transform=Affine(px, 0, x0, 0, -px, y0), compress="deflate") as d:
        d.write(arr.astype(dtype), 1)


def band_array(k: int, px: int, partial: bool) -> np.ndarray:
    n = 600 if px == 10 else 300
    w = (304 if px == 10 else 152) if partial else n
    gy, gx = np.mgrid[0:n, 0:w]
    return (1000 * (k + 1) + (gx * 3 + gy * 7) % 900 + 1).astype(np.uint16)


def mtd(iid: str, baseline: str, files: list, offsets=None, quant="10000", order=None,
        drop=(), repeat=()) -> bytes:
    names = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
    ids = order or list(range(13))
    offs = offsets or {}

    def ours(n):
        return f"B{int(n[1:]):02d}" if n[1:].isdigit() else n

    spec = "".join(f'<Spectral_Information bandId="{i}" physicalBand="{names[i]}">'
                   f"<RESOLUTION>10</RESOLUTION></Spectral_Information>" for i in ids)
    add = "".join(f'<BOA_ADD_OFFSET band_id="{i}">{offs.get(ours(names[i]), -1000)}'
                  "</BOA_ADD_OFFSET>" for i in ids if ours(names[i]) not in drop)
    add += "".join(f'<BOA_ADD_OFFSET band_id="{[ours(m) for m in names].index(n)}">'
                   f"-1000</BOA_ADD_OFFSET>" for n in repeat)
    image = "".join(f"<IMAGE_FILE>{f}</IMAGE_FILE>" for f in files)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<n1:Level-2A_User_Product xmlns:n1="https://psd-14.sentinel2.eo.esa.int/PSD/'
        'User_Product_Level-2A.xsd"><n1:General_Info><Product_Info>'
        f"<PRODUCT_URI>{iid}.SAFE</PRODUCT_URI><PROCESSING_BASELINE>{baseline}"
        "</PROCESSING_BASELINE><Product_Organisation><Granule_List><Granule>"
        f"{image}</Granule></Granule_List></Product_Organisation></Product_Info>"
        "<Product_Image_Characteristics><Special_Values><SPECIAL_VALUE_TEXT>NODATA"
        "</SPECIAL_VALUE_TEXT><SPECIAL_VALUE_INDEX>0</SPECIAL_VALUE_INDEX></Special_Values>"
        "<Special_Values><SPECIAL_VALUE_TEXT>SATURATED</SPECIAL_VALUE_TEXT>"
        "<SPECIAL_VALUE_INDEX>65535</SPECIAL_VALUE_INDEX></Special_Values>"
        f'<QUANTIFICATION_VALUES_LIST><BOA_QUANTIFICATION_VALUE unit="none">{quant}'
        "</BOA_QUANTIFICATION_VALUE><AOT_QUANTIFICATION_VALUE unit=\"none\">1000.0"
        "</AOT_QUANTIFICATION_VALUE></QUANTIFICATION_VALUES_LIST>"
        f"<BOA_ADD_OFFSET_VALUES_LIST>{add}</BOA_ADD_OFFSET_VALUES_LIST>"
        f"<Spectral_Information_List>{spec}</Spectral_Information_List>"
        "</Product_Image_Characteristics></n1:General_Info></n1:Level-2A_User_Product>"
    ).encode()


def image_files(sensed: str, other_for=None) -> list:
    granule = f"GRANULE/L2A_{'T' + TILE}_A000001_{sensed}"
    out = []
    for b in ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12", "SCL"):
        px = 10 if b in ("B02", "B03", "B04", "B08") else 20
        s = "20180112T034101" if b == other_for else sensed
        out.append(f"{granule}/IMG_DATA/R{px}m/T{TILE}_{s}_{b}_{px}m")
    return out


@pytest.fixture
def world(F, tmp_path):
    S, D = F.S, F.D
    den, s2, store, out, runs = (tmp_path / n for n in ("den", "s2", "store", "out", "runs"))
    write_tif(den / "planet" / ZONE / CUBE / "PF-SR" / "2018-01-01.tif",
              np.zeros((1024, 1024)), 3.0, "uint8", LEFT, TOP)
    place = D.Place(CUBE, CUBE + "_48N", "Renshou", EPSG)
    grid = S.fusion_grid(S.Place(CUBE, "Renshou", EPSG), den)
    rows, roots = [], {}
    for key, platform, sensed, cls, partial in ITEMS:
        iid = item_id("S2A" if platform.endswith("a") else "S2B", sensed)
        root = s2 / f"{iid}.SAFE"
        files = image_files(sensed)
        for k, f in enumerate(files):
            b = f.rsplit("_", 2)[-2]
            px = 20 if f.endswith("20m") else 10
            arr = (np.full((300, 152 if partial else 300), cls) if b == "SCL"
                   else band_array(k, px, partial))
            write_tif(root / (f + ".jp2"), arr, px, "uint8" if b == "SCL" else "uint16")
        (root / "MTD_MSIL2A.xml").write_bytes(mtd(iid, "05.00", files))
        roots[key] = (root, iid, sensed, files)
        row = {k: "" for k in S.ITEM_FIELDS}
        row.update(cube=CUBE, place="Renshou", item_id=iid, platform=platform,
                   datetime=f"{sensed[:4]}-{sensed[4:6]}-{sensed[6:8]}T03:41:01Z",
                   day=f"{sensed[:4]}-{sensed[4:6]}-{sensed[6:8]}", tile=TILE,
                   baseline="05.00", processed="20230101T000000", holds_window=True,
                   href=str(root / (files[-1] + ".jp2")), kept="True", reason="")
        assert S.store_window(row, grid, store, ()) == "read", row["error"]
        rows.append(row)
    items = S.csv_bytes(S.ITEM_FIELDS, rows)
    out.mkdir()
    (out / "items.csv").write_bytes(items)
    digest = S.sha256_bytes(items)
    (out / "fetch_audit.json").write_text(json.dumps(
        {"items_csv_sha256": digest, "failures": 0, "grids": {CUBE: grid.record()}}))
    (out / "count_audit.json").write_text(json.dumps({"inputs": {"items_csv_sha256": digest}}))
    design = SimpleNamespace(PLACES=(place,), KEPT={CUBE: 3}, ITEMS_CSV_SHA256=digest,
                             BASELINE_MAJOR="05")
    ns = SimpleNamespace(F=F, S=S, D=D, den=den, store=store, out=out, runs=runs, grid=grid,
                         roots=roots, design=design, rows=rows)
    ns.fetch = lambda **kw: F.fetch(**{**dict(design=design, den_root=den, store=store,
                                              out=out, runs=runs, git=None,
                                              environ={"CDSE_S3_KEY": KEY,
                                                       "CDSE_S3_SECRET": SECRET},
                                              process_env={}, wait=0.0, log=lambda *a: None), **kw})
    return ns


def table(path: Path) -> list:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def rewrite_mtd(world, key, **kw):
    root, iid, sensed, files = world.roots[key]
    kw.setdefault("files", files)
    (root / "MTD_MSIL2A.xml").write_bytes(mtd(iid, kw.pop("baseline", "05.00"), **kw))


def failed_errors(world, audit) -> list:
    return [r["error"] for r in table(world.runs / "bands.csv") if r["status"] == "failed"]


def test_items_with_a_clear_pixel_are_read_and_the_others_listed(world):
    audit = world.fetch()
    assert audit["failures"] == 0
    assert audit["places"][CUBE] == {"read": 2, "verified": 0, "unread": 1, "failed": 0}
    rows = table(world.runs / "bands.csv")
    unread = [r for r in rows if r["status"] == "unread"]
    assert [r["item_id"] for r in unread] == [world.roots["cloud"][1]]
    assert unread[0]["reason"] == world.F.UNREAD
    read = [r for r in rows if r["status"] == "read"]
    assert len(read) == 20
    assert [r["band"] for r in read[:10]] == list(world.D.BANDS)
    assert audit["bands_csv_sha256"] == world.S.sha256_bytes((world.runs / "bands.csv")
                                                             .read_bytes())
    stored = json.loads((world.runs / "fetch_audit.json").read_text())
    assert stored["items_csv_sha256"] == world.design.ITEMS_CSV_SHA256


def test_stored_windows_equal_the_source_pixels_with_zeros_beyond_the_file(world):
    world.fetch()
    for r in table(world.runs / "bands.csv"):
        if r["status"] != "read":
            continue
        with rasterio.open(world.store / r["path"]) as s:
            got = s.read(int(r["band_index"]))
            wt = s.transform
        with rasterio.open(r["source"]) as src:
            full = src.read(1)
            st = src.transform
        c0, r0 = int(r["col_off"]), int(r["row_off"])
        h, w = got.shape
        want = np.zeros((h, w), np.uint16)
        rr0, rr1, cc0, cc1 = max(r0, 0), min(r0 + h, full.shape[0]), max(c0, 0), min(
            c0 + w, full.shape[1])
        want[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = full[rr0:rr1, cc0:cc1]
        assert np.array_equal(got, want), r["band"]
        assert wt == (st @ Affine.translation(c0, r0) if hasattr(Affine, "__matmul__")
                      else st * Affine.translation(c0, r0))
    edge = [r for r in table(world.runs / "bands.csv") if r["item_id"] == world.roots["edge"][1]]
    with rasterio.open(world.store / edge[0]["path"]) as s:
        assert (s.read(1)[:, -50:] == 0).all() and (s.read(1)[:, :50] > 0).all()


def test_the_twenty_metre_windows_lie_on_the_classification_window(world):
    world.fetch()
    scl = {r["item_id"]: r["transform"] for r in world.rows}
    for r in table(world.runs / "bands.csv"):
        if r["status"] == "read" and r["pixel_m"] == "20":
            assert r["transform"] == scl[r["item_id"]]
    tens = {r["transform"] for r in table(world.runs / "bands.csv")
            if r["status"] == "read" and r["pixel_m"] == "10"}
    assert len(tens) == 1


def test_metadata_values_are_recorded_per_band(world):
    rewrite_mtd(world, "clear", offsets={"B05": -999, "B12": -1001})
    world.fetch()
    rows = {r["band"]: r for r in table(world.runs / "bands.csv")
            if r["item_id"] == world.roots["clear"][1]}
    assert rows["B05"]["offset"] == "-999.0" and rows["B12"]["offset"] == "-1001.0"
    assert rows["B02"]["offset"] == "-1000.0" and rows["B02"]["quantification"] == "10000.0"
    assert json.loads(rows["B02"]["special_values"]) == [["NODATA", "0"], ["SATURATED", "65535"]]
    assert rows["B02"]["product"] == world.roots["clear"][1]


def test_the_metadata_band_list_in_another_order_gives_the_same_values(F, world):
    _, iid, sensed, files = world.roots["clear"]
    offs = {"B02": -1001, "B8A": -998}
    a = F.parse_metadata(mtd(iid, "05.00", files, offsets=offs))
    order = [12, 3, 0, 8, 1, 11, 5, 2, 10, 4, 9, 7, 6]
    b = F.parse_metadata(mtd(iid, "05.00", files, offsets=offs, order=order))
    assert a == b and a["offsets"]["B02"] == -1001 and a["offsets"]["B8A"] == -998


@pytest.mark.parametrize("change, message", [
    (dict(quant="0"), "not positive"),
    (dict(quant="nan"), "not finite"),
    (dict(drop=("B11",)), "BOA_ADD_OFFSET of B11 appears 0 times"),
    (dict(repeat=("B04",)), "BOA_ADD_OFFSET of B04 appears 2 times"),
    (dict(baseline="04.00"), "baseline"),
])
def test_a_metadata_value_wrong_fails_the_item(world, change, message):
    rewrite_mtd(world, "clear", **change)
    audit = world.fetch()
    assert audit["failures"] == 1
    assert any(message in e for e in failed_errors(world, audit))


def test_a_band_stored_under_another_item_fails(world):
    _, iid, sensed, _ = world.roots["clear"]
    rewrite_mtd(world, "clear", files=image_files(sensed, other_for="B03"))
    audit = world.fetch()
    assert audit["failures"] == 1
    assert any("B03's image file" in e for e in failed_errors(world, audit))


def test_metadata_naming_another_product_fails(world):
    root, iid, sensed, files = world.roots["clear"]
    (root / "MTD_MSIL2A.xml").write_bytes(mtd(world.roots["edge"][1], "05.00", files))
    audit = world.fetch()
    assert any("names product" in e for e in failed_errors(world, audit))


def test_two_bands_of_one_size_swapped_fail(world, monkeypatch):
    real = world.F.bands_tif

    def swapped(arrays, wt, epsg, tags):
        if len(arrays) == 6:
            arrays = [arrays[1], arrays[0]] + arrays[2:]
        return real(arrays, wt, epsg, tags)

    monkeypatch.setattr(world.F, "bands_tif", swapped)
    audit = world.fetch()
    assert audit["failures"] == 2
    assert all("differs from the one read" in e for e in failed_errors(world, audit))


def test_a_second_fetch_reads_again_writes_nothing_and_the_same_table(world, monkeypatch):
    world.fetch()
    first = (world.runs / "bands.csv").read_bytes()
    stored = {p: p.read_bytes() for p in world.store.rglob("*") if p.is_file()}

    def no_write(*a, **k):
        raise AssertionError("write")

    monkeypatch.setattr(world.F, "bands_tif", no_write)
    audit = world.fetch()
    assert audit["places"][CUBE]["verified"] == 2 and audit["failures"] == 0
    assert stored == {p: p.read_bytes() for p in world.store.rglob("*") if p.is_file()}
    rows = [{k: v for k, v in r.items() if k != "status"} for r in
            table(world.runs / "bands.csv")]
    world.runs.joinpath("bands.csv").write_bytes(first)
    assert rows == [{k: v for k, v in r.items() if k != "status"}
                    for r in table(world.runs / "bands.csv")]


def test_a_stored_window_moved_by_a_pixel_fails_when_checked_again(world):
    world.fetch()
    path = world.store / world.F.item_files({"cube": CUBE,
                                             "item_id": world.roots["clear"][1]})["10m"]
    with rasterio.open(path, "r+") as d:
        d.update_tags(2, COL_OFF=str(int(d.tags(2)["COL_OFF"]) + 1))
    audit = world.fetch()
    assert any("isn't the one the frame's bounds give" in e
               for e in failed_errors(world, audit))


def test_stored_bytes_depend_on_the_arrays_alone(world, tmp_path):
    world.fetch()
    for r in world.rows:
        (tmp_path / "other" / r["path"]).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "other" / r["path"]).write_bytes((world.store / r["path"]).read_bytes())
    world.fetch(store=tmp_path / "other", runs=tmp_path / "runs2")
    for r in table(world.runs / "bands.csv"):
        if r["status"] == "read":
            assert (world.store / r["path"]).read_bytes() == (
                tmp_path / "other" / r["path"]).read_bytes()


def test_items_csv_must_be_the_one_the_plan_and_the_count_record(world):
    world.design.ITEMS_CSV_SHA256 = "0" * 64
    with pytest.raises(world.F.CheckFailed, match="the plan"):
        world.fetch()


def test_the_kept_items_must_number_as_the_plan_says(world):
    world.design.KEPT = {CUBE: 4}
    with pytest.raises(world.F.CheckFailed, match="3 kept items, not 4"):
        world.fetch()


def test_a_kept_item_at_another_baseline_stops_the_fetch(world):
    items = (world.out / "items.csv").read_text().replace(",05.00,", ",04.00,", 1)
    (world.out / "items.csv").write_text(items)
    digest = world.S.sha256_bytes(items.encode())
    world.design.ITEMS_CSV_SHA256 = digest
    for name, wrap in (("fetch_audit.json", lambda d: {**d, "items_csv_sha256": digest}),
                       ("count_audit.json", lambda d: {"inputs": {"items_csv_sha256": digest}})):
        p = world.out / name
        p.write_text(json.dumps(wrap(json.loads(p.read_text()))))
    with pytest.raises(world.F.CheckFailed, match="not 05.xx"):
        world.fetch()


def test_a_changed_classification_window_stops_the_fetch(world):
    p = world.store / world.rows[0]["path"]
    p.write_bytes(p.read_bytes() + b"\0")
    with pytest.raises(world.F.CheckFailed, match="SHA-256 differs"):
        world.fetch()


def test_the_keys_are_not_written_and_errors_are_scrubbed(world, monkeypatch):
    def leaky(*a, **k):
        raise OSError(f"denied for {KEY}:{SECRET}")

    monkeypatch.setattr(world.F, "read_small", leaky)
    audit = world.fetch()
    assert audit["failures"] == 2
    for f in (world.runs / "bands.csv", world.runs / "fetch_audit.json"):
        text = f.read_text()
        assert KEY not in text and SECRET not in text
    assert all("***" in e for e in failed_errors(world, audit))


def test_git_must_be_clean(world):
    with pytest.raises(world.F.CheckFailed, match="not a clean git checkout"):
        world.fetch(git=lambda: {"commit": "abc", "clean": False})


def test_signature_matches_aws_s_published_example(F):
    h = F.sigv4_headers("GET", "examplebucket.s3.amazonaws.com", "/test.txt",
                        "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                        "us-east-1", dt.datetime(2013, 5, 24, tzinfo=dt.timezone.utc),
                        {"Range": "bytes=0-9"})
    assert h["authorization"].endswith(
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41")


@pytest.mark.parametrize("phys, name", [("B2", "B02"), ("B8", "B08"), ("B8A", "B8A"),
                                        ("B11", "B11"), ("B1", "B01")])
def test_band_names(F, phys, name):
    assert F.band_name(phys) == name


def test_the_exact_window_agrees_with_the_count_s_floor_and_ceiling(F):
    S = F.S
    for left, top in ((LEFT, TOP), (700_001.0, 3_590_003.0), (431_234.5, 4_000_123.5)):
        g = (3.0, 0.0, left, 0.0, -3.0, top)
        for px, ox, oy in ((10, 397_960.0, 3_322_060.0), (20, 397_960.0, 3_322_060.0),
                           (20, 699_960.0, 3_600_000.0), (10, 399_960.0, 4_100_040.0)):
            t = Affine(px, 0, ox, 0, -px, oy)
            bounds = (left, top - 3072, left + 3072, top)
            assert F.exact_window(g, 1024, 1024, t, px) == S.pixel_window(t, bounds)


def test_a_source_of_another_pixel_size_fails(F):
    with pytest.raises(ValueError, match="not 10 m north-up"):
        F.exact_window((3.0, 0, LEFT, 0, -3.0, TOP), 1024, 1024,
                       Affine(20, 0, X0, 0, -20, Y0), 10)


def test_main_exits_2_on_failures_and_on_a_stopped_check(F, monkeypatch):
    monkeypatch.setattr(F, "fetch", lambda **k: {"failures": 1})
    assert F.main([]) == 2
    monkeypatch.setattr(F, "fetch", lambda **k: {"failures": 0})
    assert F.main([]) == 0

    def stop(**k):
        raise F.CheckFailed("R2", "x")

    monkeypatch.setattr(F, "fetch", stop)
    assert F.main([]) == 2


def test_the_s3_options_reach_threads_started_from_a_worker(F, monkeypatch):
    """rasterio keeps a worker thread's Env options to that thread; GDAL's own decoding threads
    see process environment variables, which the fetch sets before its threads start."""
    import concurrent.futures
    import os
    import threading

    from rasterio._env import get_gdal_config
    for k in F.S.GDAL_OPTIONS:
        monkeypatch.setenv(k, "unset")
    got = F.gdal_environment(os.environ)
    assert got == F.S.GDAL_OPTIONS
    seen = {}

    def worker():
        with rasterio.Env():
            t = threading.Thread(target=lambda: seen.update(
                {k: get_gdal_config(k, normalize=False) for k in F.S.GDAL_OPTIONS}))
            t.start()
            t.join()

    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        ex.submit(worker).result()
    assert seen == {k: str(v) for k, v in F.S.GDAL_OPTIONS.items()}


def test_the_fetch_sets_the_s3_options_before_reading(world):
    env = {}
    audit = world.fetch(process_env=env)
    assert env == world.S.GDAL_OPTIONS and audit["gdal_options"] == world.S.GDAL_OPTIONS


# more negative tests

def test_the_shift_is_affines_composition_in_either_version():
    import importlib
    from rasterio.transform import Affine
    F = importlib.import_module("pixels_or_colors_fetch")
    t = Affine(10.0, 0.0, 399960.0, 0.0, -10.0, 3400020.0)
    want = t @ Affine.translation(217, 1031) if hasattr(Affine, "__matmul__") else \
        t * Affine.translation(217, 1031)
    got = F.shifted(t, 217, 1031)
    assert tuple(got) == tuple(want)
    assert (got.c, got.f) == (399960.0 + 2170.0, 3400020.0 - 10310.0)


def test_a_stored_window_with_other_values_and_its_own_tags_fails_the_fresh_read(world):
    """Shifted pixel values under unchanged offsets, with a window hash that matches them: only a
    read from the source shows that they aren't the source's."""
    world.fetch()
    path = world.store / world.F.item_files({"cube": CUBE,
                                             "item_id": world.roots["clear"][1]})["20m"]
    with rasterio.open(path, "r+") as d:
        a = d.read(3)
        a = np.roll(a, 1, axis=1)
        d.write(a, 3)
        d.update_tags(3, WINDOW_SHA256=world.F.array_sha256(a))
    audit = world.fetch()
    assert any("differs from the one read" in e for e in failed_errors(world, audit))


def test_stored_metadata_that_differs_from_the_source_fails(world):
    world.fetch()
    path = world.store / world.F.item_files({"cube": CUBE,
                                             "item_id": world.roots["clear"][1]})["xml"]
    path.write_bytes(path.read_bytes().replace(b"</", b" </", 1))
    audit = world.fetch()
    assert any("stored metadata differs" in e for e in failed_errors(world, audit))
