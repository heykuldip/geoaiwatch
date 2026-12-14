"""A synthetic world for Post 4's build: one place, its Fusion files and labels, the labels archive,
SAFE folders of Sentinel-2 files with their metadata, and the count's and the fetch's outputs,
made by the count's and the fetch's own code. Nothing is read from the network or the repository's
data."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import importlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "posts" / "2026-12-pixels-or-colors" / "scripts"
# the plan is private: the public repository's copy runs the build as a reproduction
PLAN_PRESENT = (ROOT / "posts" / "2026-12-pixels-or-colors" / "artifacts" / "plan.json").exists()
# a clean checkout's state, for the counted path in tests
def CLEAN_GIT():
    return {"commit": "a" * 40, "clean": True}


# the build's git state in tests: a clean checkout for the counted path, none for a reproduction
GIT = CLEAN_GIT if PLAN_PRESENT else None


KEY, SECRET = "TESTKEYabcdefghij0123", "TESTSECRETzyxwvut98765432"
CUBE, AOI, NAME, EPSG, ZONE = "6466_3380_13", "6466_3380_13_48N", "Renshou", 32648, "48N"
LEFT, TOP = 399_998.5, 3_320_001.5
X0, Y0 = 397_960.0, 3_322_060.0
TILE = "48RVU"
LABEL_SUB = "48N-104E-29N-L3H-SR"
MAP_DATES = (dt.date(2018, 3, 1), dt.date(2018, 4, 1))
BANDS = ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12")
# key, platform, sensing time, the region of strict-clear pixels and its class, partial files,
# per-band offsets
ITEMS = [
    ("left_a", "sentinel-2a", "20180325T034101", "left", 4, False, {}),
    ("middle", "sentinel-2b", "20180220T034101", "middle", 5, False, {"B05": -999}),
    ("right_top", "sentinel-2a", "20180115T034101", "right_top", 6, False, {"B12": -1001}),
    ("cloud", "sentinel-2b", "20180310T034101", "none", 9, False, {}),
    ("left_b", "sentinel-2b", "20180328T034101", "left", 4, True, {}),
]


def modules():
    for p in (str(ROOT / "src"), str(SCRIPTS)):
        if p not in sys.path:
            sys.path.insert(0, p)
    names = ("pixels_or_colors_design", "pixels_or_colors_fetch", "pixels_or_colors_check",
             "pixels_or_colors_build", "s2_availability")
    return SimpleNamespace(**{n.split("_")[-1] if n != "s2_availability" else "S":
                              importlib.import_module(n) for n in names})


def write_tif(path: Path, arr: np.ndarray, px: float, dtype: str, x0=X0, y0=Y0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = arr if arr.ndim == 3 else arr[None]
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1],
                       count=arr.shape[0], dtype=dtype, crs=CRS.from_epsg(EPSG),
                       transform=Affine(px, 0, x0, 0, -px, y0), compress="deflate") as d:
        d.write(arr.astype(dtype))


def region(name: str, px: int, w: int) -> np.ndarray:
    """A mask on a source grid of px metres: thirds of the frame's span in x, from x = 400,000."""
    n = 600 if px == 10 else 300
    gx = X0 + (np.arange(w) + 0.5) * px
    gy = Y0 - (np.arange(n) + 0.5) * px
    xx, yy = np.meshgrid(gx, gy)
    third = 3072 / 3
    if name == "left":
        return xx < LEFT + third
    if name == "middle":
        return (xx >= LEFT + third - 200) & (xx < LEFT + 2 * third)
    if name == "right_top":
        return (xx >= LEFT + 2 * third) & (yy > TOP - 1536)
    return np.zeros(xx.shape, bool)


def band_array(k: int, px: int, w: int, seed: int) -> np.ndarray:
    n = 600 if px == 10 else 300
    rng = np.random.default_rng(1000 * seed + k)
    return rng.integers(1, 9000, (n, w)).astype(np.uint16)


def mtd(iid: str, files: list, offsets: dict) -> bytes:
    names = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]

    def ours(n):
        return f"B{int(n[1:]):02d}" if n[1:].isdigit() else n

    spec = "".join(f'<Spectral_Information bandId="{i}" physicalBand="{n}"/>'
                   for i, n in enumerate(names))
    add = "".join(f'<BOA_ADD_OFFSET band_id="{i}">{offsets.get(ours(n), -1000)}'
                  "</BOA_ADD_OFFSET>" for i, n in enumerate(names))
    image = "".join(f"<IMAGE_FILE>{f}</IMAGE_FILE>" for f in files)
    return (
        '<?xml version="1.0"?><n1:Level-2A_User_Product xmlns:n1="https://psd-14.sentinel2.eo'
        '.esa.int/PSD/User_Product_Level-2A.xsd"><n1:General_Info><Product_Info>'
        f"<PRODUCT_URI>{iid}.SAFE</PRODUCT_URI><PROCESSING_BASELINE>05.00"
        "</PROCESSING_BASELINE><Product_Organisation><Granule_List><Granule>"
        f"{image}</Granule></Granule_List></Product_Organisation></Product_Info>"
        "<Product_Image_Characteristics><Special_Values><SPECIAL_VALUE_TEXT>NODATA"
        "</SPECIAL_VALUE_TEXT><SPECIAL_VALUE_INDEX>0</SPECIAL_VALUE_INDEX></Special_Values>"
        '<QUANTIFICATION_VALUES_LIST><BOA_QUANTIFICATION_VALUE unit="none">10000'
        "</BOA_QUANTIFICATION_VALUE></QUANTIFICATION_VALUES_LIST>"
        f"<BOA_ADD_OFFSET_VALUES_LIST>{add}</BOA_ADD_OFFSET_VALUES_LIST>"
        f"<Spectral_Information_List>{spec}</Spectral_Information_List>"
        "</Product_Image_Characteristics></n1:General_Info></n1:Level-2A_User_Product>"
    ).encode()


def label_raw(seed: int) -> np.ndarray:
    """Seven channels: stripes of the five retained classes, a block not one-hot, a wetland
    block, a one-pixel feature."""
    order = ("agriculture", "forest_veg", "impervious", "soil", "water")
    chans = ("impervious", "agriculture", "forest_veg", "wetlands", "soil", "water", "snow_ice")
    cls = (np.arange(1024)[None, :] // (37 + seed)) % 5
    cls = np.broadcast_to(cls, (1024, 1024)).copy()
    raw = np.zeros((7, 1024, 1024), np.uint8)
    for k, name in enumerate(order):
        raw[chans.index(name)][cls == k] = 255
    raw[:, 100:120, 100:120] = 0
    raw[0, 100:120, 100:120] = raw[1, 100:120, 100:120] = 255
    raw[:, 600:630, 600:630] = 0
    raw[3, 600:630, 600:630] = 255
    raw[:, 300, 300] = 0
    raw[chans.index("water"), 300, 300] = 255
    return raw


def make_world(tmp: Path) -> SimpleNamespace:
    M = modules()
    S, D, F = M.S, M.design, M.fetch
    den, s2, store, out, runs, refs = (tmp / n for n in ("den", "s2", "store", "out", "runs",
                                                         "refs"))
    planet = den / "planet"
    rng = np.random.default_rng(7)
    lines, labels_zip, early = [], {}, {}
    write_tif(planet / ZONE / CUBE / "PF-SR" / "2018-01-01.tif",
              np.ones((4, 1024, 1024)), 3.0, "int16", LEFT, TOP)
    for k, md in enumerate(MAP_DATES):
        sr = rng.integers(1, 10_000, (4, 1024, 1024)).astype(np.int16)
        sr[0, 0, :3] = (0, -5, 12_000)
        p_sr = planet / ZONE / CUBE / "PF-SR" / f"{md.isoformat()}.tif"
        write_tif(p_sr, sr, 3.0, "int16", LEFT, TOP)
        p_lab = planet / "labels" / AOI / "Labels" / "Raster" / LABEL_SUB / \
            f"{LABEL_SUB}-{md.isoformat()}.tif"
        write_tif(p_lab, label_raw(k), 3.0, "uint8", LEFT, TOP)
        lines.append(f"{hashlib.sha256(p_sr.read_bytes()).hexdigest()}  "
                     f"{p_sr.relative_to(den).as_posix()}")
        member = f"labels/{AOI}/Labels/Raster/{LABEL_SUB}/{LABEL_SUB}-{md.isoformat()}.tif"
        labels_zip[member] = p_lab.read_bytes()
        labels_zip[f"labels/{AOI}/Labels/Vector/Water/{LABEL_SUB}/{LABEL_SUB}-"
                   f"{md.isoformat()}.geojson"] = b"{}"
        if md >= D.FIRST_REAL_DAYS_LABEL:
            lines.append(f"{hashlib.sha256(p_lab.read_bytes()).hexdigest()}  "
                         f"{p_lab.relative_to(den).as_posix()}")
        else:
            early[md] = p_lab
    refs.mkdir(parents=True)
    (refs / "inputs.sha256").write_text("\n".join(lines) + "\n")
    with zipfile.ZipFile(den / "labels.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name, raw in labels_zip.items():
            z.writestr(name, raw)
    sha512 = hashlib.sha512((den / "labels.zip").read_bytes()).hexdigest()
    grid = S.fusion_grid(S.Place(CUBE, NAME, EPSG), den)
    rows = []
    for j, (key, platform, sensed, where, cls, partial, offs) in enumerate(ITEMS):
        iid = f"{'S2A' if platform.endswith('a') else 'S2B'}_MSIL2A_{sensed}_N0500_R061_T{TILE}" \
              "_20230101T000000"
        root = s2 / f"{iid}.SAFE"
        granule = f"GRANULE/L2A_T{TILE}_A000001_{sensed}"
        files = []
        for k, b in enumerate(BANDS + ("SCL",)):
            px = 10 if b in BANDS[:4] else 20
            f = f"{granule}/IMG_DATA/R{px}m/T{TILE}_{sensed}_{b}_{px}m"
            files.append(f)
            n = 600 if px == 10 else 300
            w = (304 if px == 10 else 152) if partial else n
            if b == "SCL":
                arr = np.where(region(where, 20, w), cls, 9).astype(np.uint8)
            else:
                arr = band_array(k, px, w, j)
            write_tif(root / (f + ".jp2"), arr, px, "uint8" if b == "SCL" else "uint16")
        (root / "MTD_MSIL2A.xml").write_bytes(mtd(iid, files, offs))
        day = f"{sensed[:4]}-{sensed[4:6]}-{sensed[6:8]}"
        row = {k: "" for k in S.ITEM_FIELDS}
        row.update(cube=CUBE, place=NAME, item_id=iid, platform=platform,
                   datetime=f"{day}T03:41:01Z", day=day, tile=TILE, baseline="05.00",
                   processed="20230101T000000", holds_window=True,
                   href=str(root / (files[-1] + ".jp2")), kept="True", reason="")
        assert S.store_window(row, grid, store, ()) == "read", row["error"]
        rows.append(row)
    rows.sort(key=lambda r: (r["day"], r["platform"]))
    out.mkdir(parents=True)
    items = S.csv_bytes(S.ITEM_FIELDS, rows)
    (out / "items.csv").write_bytes(items)
    digest = S.sha256_bytes(items)
    (out / "fetch_audit.json").write_text(json.dumps(
        {"items_csv_sha256": digest, "failures": 0, "grids": {CUBE: grid.record()}}))
    place = S.Place(CUBE, NAME, EPSG)
    S.count(places=(place,), den_root=den, store=store, out=out, git=None, log=lambda *a: None)
    fetch_design = SimpleNamespace(PLACES=(D.Place(CUBE, AOI, NAME, EPSG),), KEPT={CUBE: 5},
                                   ITEMS_CSV_SHA256=digest, BASELINE_MAJOR="05")
    audit = F.fetch(design=fetch_design, den_root=den, store=store, out=out, runs=runs,
                    git=CLEAN_GIT, environ={"CDSE_S3_KEY": KEY, "CDSE_S3_SECRET": SECRET},
                    process_env={}, wait=0.0, log=lambda *a: None)
    assert audit["failures"] == 0
    # the near-infrared post's support, and the coverage totals, from the world itself
    K = M.check
    sup = []
    for md in MAP_DATES:
        with rasterio.open(planet / "labels" / AOI / "Labels" / "Raster" / LABEL_SUB /
                           f"{LABEL_SUB}-{md.isoformat()}.tif") as s:
            lab = K.decode_label(s.read())
        for q, (r0, c0) in {"NW": (0, 0), "NE": (0, 512), "SW": (512, 0),
                            "SE": (512, 512)}.items():
            ql = lab[r0:r0 + 512, c0:c0 + 512]
            for seed in (0, 1):
                sup.append({"fold": q, "seed": seed, "epoch": 120, "cube": AOI,
                            "date": md.isoformat(),
                            **{f"sup_{c}": float((ql == k).sum())
                               for k, c in enumerate(K.RETAINED)}})
    buf = io.StringIO()
    w_ = csv.DictWriter(buf, fieldnames=list(sup[0]))
    w_.writeheader()
    w_.writerows(sup)
    (refs / "cell_level.csv").write_text(buf.getvalue())
    (refs / "screen_result.json").write_text(json.dumps(
        {"retained_classes": list(D.CLASSES), "eligible_aois": [AOI]}))
    windows = list(csv.DictReader(open(out / "windows.csv")))
    covered = {n: 0 for n in (30, 60, 90)}
    folds30 = {q: 0 for q in ("NW", "NE", "SW", "SE")}
    for r in windows:
        if r["quarter"] != "all" and dt.date.fromisoformat(r["map_date"]) in MAP_DATES:
            if r["n_clear_strict"] == r["n_pixels"]:
                covered[int(r["window_days"])] += 1
                if r["window_days"] == "30":
                    folds30[r["quarter"]] += 1
    design = SimpleNamespace(**{k: getattr(D, k) for k in dir(D) if k.isupper()})
    design.PLACES = (D.Place(CUBE, AOI, NAME, EPSG),)
    design.MAP_DATES = MAP_DATES
    design.KEPT = {CUBE: 5}
    design.ITEMS_CSV_SHA256 = digest
    design.AVAILABILITY = out
    design.LABELS_ZIP_SHA512 = sha512
    design.EDGES = {}
    design.COVERED_ALL = covered
    design.COVERED_30_FOLDS = folds30
    design.OFFSET_FRAMES = {CUBE: sum(1 for r in windows if r["quarter"] == "all"
                                      and r["window_days"] == "90"
                                      and dt.date.fromisoformat(r["map_date"]) in MAP_DATES
                                      and r["n_clear_strict"] == r["n_pixels"])}
    design.REFERENCES = {"items": out / "items.csv", "fetch_audit": out / "fetch_audit.json",
                         "windows": out / "windows.csv", "count_audit": out / "count_audit.json",
                         "counts": out / "counts.sha256",
                         "real_days_inputs": refs / "inputs.sha256",
                         "screen": refs / "screen_result.json",
                         "near_infrared_cells": refs / "cell_level.csv"}
    return SimpleNamespace(M=M, den=den, s2=s2, store=store, out=out, runs=runs, refs=refs,
                           design=design, grid=grid, rows=rows, early=early)
