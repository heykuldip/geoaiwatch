"""Offline tests of Post 4's build (pixels_or_colors_build.py) and its second implementations
(pixels_or_colors_check.py), on the synthetic world of pixels_or_colors_fixtures.py."""
from __future__ import annotations

import ast
import csv
import io
import json
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
import pixels_or_colors_fixtures as W  # noqa: E402


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.make_world(tmp_path_factory.mktemp("world"))


@pytest.fixture
def world(base, tmp_path):
    """A copy of the world, so a test can break it."""
    for n in ("den", "s2", "store", "out", "runs", "refs"):
        shutil.copytree(getattr(base, n), tmp_path / n)
    ns = W.make_world.__globals__["SimpleNamespace"](**vars(base))
    for n in ("den", "s2", "store", "out", "runs", "refs"):
        setattr(ns, n, tmp_path / n)
    ns.early = {md: tmp_path / "den" / p.relative_to(base.den) for md, p in base.early.items()}
    d = W.make_world.__globals__["SimpleNamespace"](**vars(base.design))
    d.AVAILABILITY = ns.out
    d.REFERENCES = {k: tmp_path / Path(v).relative_to(Path(v).parents[1])
                    for k, v in base.design.REFERENCES.items()}
    ns.design = d
    ns.B = base.M.build
    ns.K = base.M.check
    ns.build = lambda **kw: ns.B.build(**{**dict(design=d, den_root=ns.den, store=ns.store,
                                                 runs=ns.runs, git=W.GIT,
                                                 require_plan=W.PLAN_PRESENT,
                                                 log=lambda *a: None), **kw})
    return ns


@pytest.fixture(scope="module")
def built(base, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("built")
    for n in ("den", "s2", "store", "out", "runs", "refs"):
        shutil.copytree(getattr(base, n), tmp / n)
    d = W.make_world.__globals__["SimpleNamespace"](**vars(base.design))
    d.AVAILABILITY = tmp / "out"
    d.REFERENCES = {k: tmp / Path(v).relative_to(Path(v).parents[1])
                    for k, v in base.design.REFERENCES.items()}
    B = base.M.build
    audit = B.build(design=d, den_root=tmp / "den", store=tmp / "store", runs=tmp / "runs",
                    git=W.GIT, require_plan=W.PLAN_PRESENT, log=lambda *a: None)
    return W.make_world.__globals__["SimpleNamespace"](audit=audit, tmp=tmp, B=B, base=base)


def frame(built, md):
    with np.load(built.tmp / "store" / "frames" / f"{W.CUBE}_{md.isoformat()}.npz") as z:
        return {k: z[k] for k in z.files}


def item_of(base, key):
    sensed = next(it[2] for it in W.ITEMS if it[0] == key)
    return next(r for r in base.rows if sensed in r["item_id"])


def band_value(base, key, band, x, y):
    """A source file's DN at a point, and the item's offset for the band."""
    r = item_of(base, key)
    root = Path(r["href"]).parents[4]
    sensed = next(it[2] for it in W.ITEMS if it[0] == key)
    px = 10 if band in W.BANDS[:4] else 20
    p = root / f"GRANULE/L2A_T{W.TILE}_A000001_{sensed}/IMG_DATA/R{px}m/" \
               f"T{W.TILE}_{sensed}_{band}_{px}m.jp2"
    with rasterio.open(p) as s:
        row, col = int((s.transform.f - y) // px), int((x - s.transform.c) // px)
        dn = int(s.read(1)[row, col]) if 0 <= col < s.width else 0
    offs = next(it[6] for it in W.ITEMS if it[0] == key)
    return dn, offs.get(band, -1000)


# the build as a whole

def test_the_build_writes_its_records_and_frames(built):
    runs = built.tmp / "runs"
    for name in built.B.OUTPUTS:
        assert (runs / name).exists(), name
    lines = (runs / "frames.sha256").read_text().splitlines()
    assert len(lines) == len(W.MAP_DATES)
    for line in lines:
        sha, rel = line.split()
        assert built.B.S.sha256(built.tmp / "store" / rel) == sha
    audit = json.loads((runs / "build_audit.json").read_text())
    for name in ("inputs.sha256", "frames.sha256", "coverage.csv", "boundary.csv",
                 "offsets.csv", "classification_by_class.csv", "bands.csv"):
        assert audit["records_sha256"][name] == built.B.S.sha256(runs / name)
    assert [r["equal"] for r in audit["early_labels"]] == [True]
    assert audit["range_counts"]["pf_sr_below_1_above_10000"][0] == [2 * len(W.MAP_DATES),
                                                                     len(W.MAP_DATES)]


def test_a_pixel_s_composite_is_the_median_of_its_views(built):
    md = W.MAP_DATES[1]
    fr = frame(built, md)
    a, _, c, _, _, f = built.base.grid.transform
    i, j = 700, 50                      # left third, below the partial file's reach: one view
    x, y = c + (j + 0.5) * a, f - (i + 0.5) * 3.0
    assert fr["window"][i, j] == 30 and fr["mask"][i, j] == 1
    for k, b in enumerate(W.BANDS):
        vals = sorted((dn + off) / 10_000 for dn, off in (
            band_value(built.base, key, b, x, y) for key in ("left_a", "left_b"))
            if dn > 0)
        want = vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1]
                                                           + vals[len(vals) // 2]) / 2
        assert fr["composite"][k, i, j] == np.float32(want), b
    assert fr["views"][i, j] == 2


def test_older_windows_and_uncovered_pixels(built):
    fr = frame(built, W.MAP_DATES[1])
    assert set(np.unique(fr["window"])) >= {30, 60, 90, 0}
    none = fr["window"] == 0
    assert (fr["mask"][none] == 0).all() and (fr["composite"][:, none] == 0).all()
    assert (fr["views"][fr["window"] == 60] >= 1).all()


def test_a_pixel_s_averaged_value_is_its_10_m_cell_s_mean(built):
    fr = frame(built, W.MAP_DATES[0])
    a, _, c, _, _, f = built.base.grid.transform
    i, j = 500, 500
    x, y = Fraction(c) + Fraction(2 * j + 1, 2) * 3, Fraction(f) - Fraction(2 * i + 1, 2) * 3
    cx, cy = (x // 10) * 10, -((-y) // 10) * 10      # a centre on an edge goes east and south
    jj = [k for k in range(1024) if cx <= Fraction(c) + Fraction(2 * k + 1, 2) * 3 < cx + 10]
    ii = [k for k in range(1024) if cy - 10 < Fraction(f) - Fraction(2 * k + 1, 2) * 3 <= cy]
    for band in range(4):
        codes = fr["sr"][band][np.ix_(ii, jj)].astype(np.int64)
        assert fr["averaged"][band, i, j] == np.float32(codes.sum() / (codes.size * 10_000))


def test_the_boundary_band_and_the_halves(built):
    rows = list(csv.DictReader(open(built.tmp / "runs" / "boundary.csv")))
    assert len(rows) == 4 * len(W.MAP_DATES)
    for q in ("NW", "NE", "SW", "SE"):
        mine = sorted((r for r in rows if r["quarter"] == q), key=lambda r: int(r["rank"]))
        shares = [Fraction(r["share"]) for r in mine]
        assert shares == sorted(shares, reverse=True)
        assert [r["half"] for r in mine] == ["more", "other"]
    fr = frame(built, W.MAP_DATES[0])
    assert fr["boundary"][300, 300] == 1            # the one-pixel feature
    assert fr["boundary"][110, 110] == 255          # not one-hot: ignored


def test_the_offset_recovers_a_known_shift_and_a_constant_is_undefined(built):
    B = built.B
    rng = np.random.default_rng(3)
    base = rng.normal(size=(140, 140))
    ky, kx = np.meshgrid(np.fft.fftfreq(140), np.fft.fftfreq(140), indexing="ij")
    phase = np.exp(-2j * np.pi * (ky * 2.3 + kx * -1.7))
    shifted = np.real(np.fft.ifft2(np.fft.fft2(base) * phase))
    got = B.phase_correlation(shifted[10:130, 10:130], base[10:130, 10:130])
    assert abs(got["rows"] - 2.3) < 0.05 and abs(got["cols"] + 1.7) < 0.05
    assert 0 < got["peak"] <= 1
    assert "undefined" in B.phase_correlation(np.ones((50, 50)), base[:50, :50])


def test_check_inputs_writes_nothing(world):
    before = sorted(p.name for p in world.runs.iterdir())
    out = world.build(check_inputs=True)
    assert out["R1"] == out["R8"] == "pass" and out["frames"] == len(W.MAP_DATES)
    assert out["early_labels"] == 1
    assert sorted(p.name for p in world.runs.iterdir()) == before


# each check stops the build

def test_r1_a_pf_sr_file_other_than_the_real_days_post_s(world):
    p = world.refs / "inputs.sha256"
    p.write_text(p.read_text().replace(p.read_text()[:4], "0000", 1))
    with pytest.raises(world.B.CheckFailed, match="R1.*real-days"):
        world.build()


def test_r1_an_early_label_permuted_within_a_quarter_keeping_its_counts(world):
    md = min(world.early)
    p = world.early[md]
    with rasterio.open(p, "r+") as d:
        a = d.read()
        block = a[:, 0:512, 0:512].reshape(7, -1)
        perm = np.random.default_rng(0).permutation(block.shape[1])
        a[:, 0:512, 0:512] = block[:, perm].reshape(7, 512, 512)
        d.write(a)
    with pytest.raises(world.B.CheckFailed, match="R1.*differs from labels"):
        world.build()


def test_r1_an_archive_other_than_the_published_one(world):
    world.design.LABELS_ZIP_SHA512 = "0" * 128
    with pytest.raises(world.B.CheckFailed, match="SHA-512"):
        world.build()


def test_r1_a_label_s_two_channels_swapped(world):
    md = world.design.MAP_DATES[1]
    p = next((world.den / "planet" / "labels").rglob(f"*{md.isoformat()}.tif"))
    with rasterio.open(p, "r+") as d:
        a = d.read()
        d.write(a[[1, 0, 2, 3, 4, 5, 6]])
    with pytest.raises(world.B.CheckFailed, match="R1"):
        world.build()


def test_r2_a_stored_band_s_tag_changed(world):
    r = world.rows[-1]
    path = world.store / world.B.F.item_files(r)["20m"]
    if not path.exists():
        r = world.rows[0]
        path = world.store / world.B.F.item_files(r)["20m"]
    with rasterio.open(path, "r+") as d:
        d.update_tags(3, WINDOW_SHA256="0" * 64)
    with pytest.raises(world.B.CheckFailed, match="R2"):
        world.build()


def rebind_count(world):
    """The count's audit made to name its tables as they now are: a wrong table that is
    consistent with its audit, which only the build's own checks can catch."""
    p = world.out / "count_audit.json"
    audit = json.loads(p.read_text())
    audit["windows_csv_sha256"] = world.B.S.sha256(world.out / "windows.csv")
    audit["counts_sha256_sha256"] = world.B.S.sha256(world.out / "counts.sha256")
    p.write_text(json.dumps(audit))


def test_r3_an_acquisition_count_other_than_the_count_s(world):
    p = world.out / "windows.csv"
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        if r["map_date"] == world.design.MAP_DATES[1].isoformat() and r["window_days"] == "60":
            r["acquisitions"] = str(int(r["acquisitions"]) + 1)
    p.write_bytes(world.B.S.csv_bytes(list(rows[0]), rows))
    rebind_count(world)
    with pytest.raises(world.B.CheckFailed, match="R3"):
        world.build()


def test_r4_a_count_changed_at_one_pixel(world):
    p = world.store / "counts" / f"{W.CUBE}.npz"
    arrays = world.B.S.load_counts(p)
    arrays[f"{world.design.MAP_DATES[1]}_60_strict"][5, 5] += 1
    raw = world.B.S.save_counts(p, arrays)
    (world.out / "counts.sha256").write_text(
        f"{world.B.S.sha256_bytes(raw)}  counts/{W.CUBE}.npz\n")
    rebind_count(world)
    with pytest.raises(world.B.CheckFailed, match="R4"):
        world.build()


def test_r5_the_upper_middle_in_place_of_the_mean(world, monkeypatch):
    def upper(values, views):
        k = views.sum(axis=0)
        s = np.sort(np.where(views, values, np.nan), axis=0)
        hi = np.take_along_axis(s, np.maximum(k // 2, 0)[None], 0)[0]
        return np.where(k > 0, hi, 0.0)

    monkeypatch.setattr(world.B, "median_views", upper)
    with pytest.raises(world.B.CheckFailed, match="R5"):
        world.build()


def test_r5_one_item_s_offset_misread(world, monkeypatch):
    real = world.B.load_bands

    def wrong(*a, **k):
        out, sha = real(*a, **k)
        first = next(v for v in out.values() if v is not None)
        first["offsets"]["B05"] += 1
        return out, sha

    monkeypatch.setattr(world.B, "load_bands", wrong)
    with pytest.raises(world.B.CheckFailed, match="R5"):
        world.build()


def test_r6_a_centre_on_an_edge_taken_west(world, monkeypatch):
    real = world.B.S.containing

    def west(grid, t, shape):
        rr, cc, inside = real(grid, t, shape)
        if t.a == 10:
            cc = cc.copy()
            col = int(np.flatnonzero(np.diff(cc[0]) > 0)[0]) + 1
            cc[:, col] -= 1
        return rr, cc, inside

    monkeypatch.setattr(world.B.S, "containing", west)
    with pytest.raises(world.B.CheckFailed, match="R5|R6"):
        world.build()


def test_r6_an_averaged_value_off(world, monkeypatch):
    real = world.B.averaged_bincount

    def off(codes, idx, shape):
        out, n = real(codes, idx, shape)
        out[0, 7, 7] += np.float32(1e-3)
        return out, n

    monkeypatch.setattr(world.B, "averaged_bincount", off)
    with pytest.raises(world.B.CheckFailed, match="R6"):
        world.build()


def test_r8_support_other_than_the_near_infrared_post_s(world):
    p = world.refs / "cell_level.csv"
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        if r["fold"] == "NE":
            r["sup_water"] = str(float(r["sup_water"]) + 1)
    p.write_bytes(world.B.S.csv_bytes(list(rows[0]), rows))
    with pytest.raises(world.B.CheckFailed, match="R8"):
        world.build()


def test_r9_a_flag_flipped(world, monkeypatch):
    real = world.B.boundary_sat

    def flipped(label, half=3):
        flags, near = real(label, half)
        flags = flags.copy()
        flags[1000, 1000] = 1 - flags[1000, 1000] if flags[1000, 1000] != 255 else 0
        return flags, near

    monkeypatch.setattr(world.B, "boundary_sat", flipped)
    with pytest.raises(world.B.CheckFailed, match="R9"):
        world.build()


def test_r14_a_reproduction_where_the_plan_is_present(world, monkeypatch):
    frozen = {"plan.json": world.design.PLAN_SHA256, "plan.md": world.design.PLAN_MD_SHA256,
              "amendments.json": world.design.AMENDMENTS_SHA256}
    monkeypatch.setattr(world.B, "plan_state", lambda design=None: dict(frozen))
    with pytest.raises(world.B.CheckFailed, match="R14.*this copy has it"):
        world.build(require_plan=False)


# the second implementations

def test_the_check_module_imports_none_of_the_build_s_code(base):
    tree = ast.parse(Path(base.M.check.__file__).read_text())
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
             for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree)
                                  if isinstance(n, ast.ImportFrom) and n.module}
    assert names <= {"__future__", "math", "re", "xml", "fractions", "datetime", "numpy",
                     "struct", "zlib", "csv", "io"}


@pytest.mark.parametrize("left, top", [(399_998.5, 3_320_001.5), (700_001.0, 3_590_003.0),
                                       (431_234.5, 4_000_123.5)])
def test_the_oracle_agrees_with_the_count_s_exact_rule(base, left, top):
    S, K = base.M.S, base.M.check
    from rasterio.transform import Affine
    grid = S.Grid(cube="x", epsg=32648, width=1024, height=1024,
                  transform=(3.0, 0.0, left, 0.0, -3.0, top), bounds=(), corners=(), bbox=(),
                  path="", sha256="")
    for px, x0, y0 in ((10, 397_960.0, 4_100_040.0), (20, 397_960.0, 4_100_040.0),
                       (10, 699_960.0, 3_600_000.0)):
        c0 = (left - x0) // px
        r0 = (y0 - top) // px
        t = Affine(px, 0, x0 + c0 * px, 0, -px, y0 - r0 * px)
        rr, cc, _ = S.containing(grid, t, (400, 400))
        assert np.array_equal(cc[0], K.oracle_indices(left, 3.0, 1024, t.c, px, "x"))
        assert np.array_equal(rr[:, 0], K.oracle_indices(top, -3.0, 1024, t.f, px, "y"))


def test_the_two_boundary_implementations_agree_on_random_labels(base):
    B, K = base.M.build, base.M.check
    rng = np.random.default_rng(5)
    for _ in range(3):
        lab = rng.choice([0, 1, 2, 3, 4, 255], size=(64, 80), p=[.3, .3, .2, .1, .05, .05])
        lab = lab.astype(np.uint8)
        assert np.array_equal(B.boundary_sat(lab)[0], K.boundary_flags(lab))


def test_a_feature_narrower_than_the_square_and_the_frame_s_edge(base):
    K = base.M.check
    lab = np.zeros((20, 20), np.uint8)
    lab[10, 10] = 4
    flags = K.boundary_flags(lab)
    assert flags[10, 10] == 1 and flags[7, 7] == 1 and flags[6, 6] == 0
    lab = np.zeros((20, 20), np.uint8)
    lab[0, 19] = 2
    flags = K.boundary_flags(lab)
    assert flags[3, 16] == 1 and flags[4, 16] == 0
    lab = np.full((9, 9), 255, np.uint8)
    lab[4, 4] = 1
    assert K.boundary_flags(lab)[4, 4] == 0


def test_the_halves_tie_break_by_place_then_date(base):
    K = base.M.check
    stats = [(1, "2018-01-01", 1, 2, "b"), (0, "2018-02-01", 2, 4, "a2"),
             (0, "2018-01-01", 2, 4, "a1"), (0, "2018-03-01", 3, 4, "top")]
    assert K.halves(stats) == ["top", "a1", "a2", "b"]


def test_the_independent_label_decode(base):
    K = base.M.check
    raw = np.zeros((7, 2, 3), np.uint8)
    raw[1, 0, 0] = 255                # agriculture
    raw[3, 0, 1] = 255                # wetlands: ignored
    raw[0, 0, 2] = raw[5, 0, 2] = 255  # two channels: ignored
    raw[5, 1, 0] = 255                # water
    assert K.decode_label(raw).tolist() == [[0, 255, 255], [4, 255, 255]]


def test_the_independent_metadata_parse_agrees_with_the_fetch_s(base):
    raw = W.mtd("S2A_X", [], {"B05": -999, "B8A": -998})
    off, q = base.M.check.metadata_values(raw)
    meta = base.M.fetch.parse_metadata(raw)
    assert q == meta["quantification"] and all(off[b] == meta["offsets"][b] for b in W.BANDS)


def test_r8_is_checked_with_the_inputs(world):
    p = world.refs / "cell_level.csv"
    rows = list(csv.DictReader(open(p)))
    rows[0]["sup_soil"] = str(float(rows[0]["sup_soil"]) - 1)
    p.write_bytes(world.B.S.csv_bytes(list(rows[0]), rows))
    with pytest.raises(world.B.CheckFailed, match="R8"):
        world.build(check_inputs=True)


def test_r7_the_frames_covered_at_every_pixel_number_as_the_plan_says(world):
    world.design.OFFSET_FRAMES = {W.CUBE: 5}
    with pytest.raises(world.B.CheckFailed, match="R7.*covered at every pixel"):
        world.build()


# a copy without the plan, as the public repository is

def test_a_copy_without_the_plan_builds_only_as_a_reproduction(world, tmp_path):
    d = world.design
    d.PLAN, d.PLAN_MD, d.AMENDMENTS, d.AMENDMENT_2 = (tmp_path / n for n in
                                                      ("p.json", "p.md", "a.json", "a2.json"))
    with pytest.raises(world.B.CheckFailed, match="R14.*plan is absent"):
        world.build(require_plan=True)
    audit = world.build(require_plan=False)
    assert audit["plan_sha256"] == world.B.ABSENT and audit["reproduction"] is True
    (tmp_path / "p.json").write_text("{}")
    with pytest.raises(world.B.CheckFailed, match="R14"):
        world.build(require_plan=False)


# more negative tests

def test_r5_a_band_array_misread_after_its_bytes_were_read(world, monkeypatch):
    """The check module decodes the stored bytes itself, so a fault in the build's reader after
    the read is still caught."""
    real = world.B.load_bands

    def misread(*a, **k):
        out, sha = real(*a, **k)
        for v in out.values():
            if v is not None:
                v["arrays"]["B05"] = v["arrays"]["B05"] + 1
        return out, sha

    monkeypatch.setattr(world.B, "load_bands", misread)
    with pytest.raises(world.B.CheckFailed, match="R5"):
        world.build()


def test_r5_an_uncovered_pixel_given_a_value(world, monkeypatch):
    """A composite where no view exists differs from the check's zero."""
    real = world.B.median_views

    def filled(values, views):
        out = real(values, views)
        return np.where(views.sum(axis=0) == 0, np.float32(1), out)

    monkeypatch.setattr(world.B, "median_views", filled)
    with pytest.raises(world.B.CheckFailed, match="R5"):
        world.build()


def test_r6_a_20_m_centre_on_an_edge_taken_west(world, monkeypatch):
    """R6 compares every native grid's indices before any value, so a misplaced 20 m column is
    caught as R6 even where the scene would hide it in the values."""
    real = world.B.S.containing

    def west(grid, t, shape):
        rr, cc, inside = real(grid, t, shape)
        if t.a == 20:
            cc = cc.copy()
            col = int(np.flatnonzero(np.diff(cc[0]) > 0)[0]) + 1
            cc[:, col] -= 1
        return rr, cc, inside

    monkeypatch.setattr(world.B.S, "containing", west)
    with pytest.raises(world.B.CheckFailed, match="R6"):
        world.build()


def test_r4_an_audit_with_the_same_count_and_another_item(world, monkeypatch):
    """R4 compares the items by window, not only their number."""
    real = world.K.audit_pixel

    def renamed(*a, **k):
        got = real(*a, **k)
        if got["ids"]:
            got["ids"] = ["S2X_" + got["ids"][0]] + got["ids"][1:]
        return got

    monkeypatch.setattr(world.K, "audit_pixel", renamed)
    with pytest.raises(world.B.CheckFailed, match="R4"):
        world.build()


def rebind_bands(world, rows):
    p = world.runs / "bands.csv"
    p.write_bytes(world.B.S.csv_bytes(list(rows[0]), rows))
    fa = json.loads((world.runs / "fetch_audit.json").read_text())
    fa["bands_csv_sha256"] = world.B.S.sha256(p)
    (world.runs / "fetch_audit.json").write_text(json.dumps(fa))


@pytest.mark.parametrize("change", ["duplicate", "extra", "status"])
def test_r2_bands_csv_rows_other_than_one_read_per_band(world, change):
    """bands.csv bound to the fetch's audit, but with a row repeated, an item outside the kept
    ones, or a status other than read or verified."""
    rows = list(csv.DictReader(open(world.runs / "bands.csv")))
    read = next(r for r in rows if r["status"] in ("read", "verified"))
    if change == "duplicate":
        rows.insert(rows.index(read), dict(read))
    elif change == "extra":
        rows.append({**read, "item_id": "S2B_MSIL2A_EXTRA"})
    else:
        read["status"] = "present"
    rebind_bands(world, rows)
    with pytest.raises(world.B.CheckFailed, match="R2"):
        world.build()


def test_r1_a_label_raster_dated_outside_the_map_dates(world):
    """An extra label raster is refused, not ignored."""
    md = world.design.MAP_DATES[1]
    p = next((world.den / "planet" / "labels").rglob(f"*{md.isoformat()}.tif"))
    shutil.copy(p, p.with_name(p.name.replace(md.isoformat(), "2019-02-01")))
    with pytest.raises(world.B.CheckFailed, match="R1.*outside the plan's map dates"):
        world.build()


def test_r1_a_screen_with_other_classes(world):
    p = world.design.REFERENCES["screen"]
    s = json.loads(Path(p).read_text())
    s["retained_classes"] = list(s["retained_classes"])[::-1]
    Path(p).write_text(json.dumps(s))
    with pytest.raises(world.B.CheckFailed, match="R1.*screen_result"):
        world.build()


def test_r7_windows_csv_with_a_repeated_or_an_extra_key(world):
    raw = (world.out / "windows.csv").read_bytes()
    assert len(world.B.windows_table(raw, world.design)) > 0
    lines = raw.decode().splitlines(keepends=True)
    with pytest.raises(world.B.CheckFailed, match="R7.*repeated"):
        world.B.windows_table("".join(lines + [lines[1]]).encode(), world.design)
    first = next(csv.DictReader(io.StringIO(raw.decode())))
    extra = lines[1].replace(first["map_date"], "2021-02-01", 1)
    with pytest.raises(world.B.CheckFailed, match="R7.*extra"):
        world.B.windows_table("".join(lines + [extra]).encode(), world.design)
    with pytest.raises(world.B.CheckFailed, match="R7.*missing"):
        world.B.windows_table("".join(lines[:-1]).encode(), world.design)


def test_r14_a_reference_manifest_listing_a_path_twice(world):
    raw = b"%s  a.npz\n%s  a.npz\n" % (b"0" * 64, b"1" * 64)
    with pytest.raises(world.B.CheckFailed, match="R14.*twice"):
        world.B.reference_hashes(raw)


def test_the_label_decoder_is_among_the_build_s_code(base):
    B = base.M.build
    rels = {B.S.relative(f, B.D.REPO) for f in B.CODE_FILES}
    assert "src/geoaiwatch/labels.py" in rels


def test_r9_boundary_csv_with_a_half_changed(world, monkeypatch):
    """boundary.csv as written is checked against the check module's own counts and sort, so a
    half changed after the halves were drawn is caught."""
    seen = {}
    real = world.B.boundary_problems

    def spy(raw, kcounts, design):
        seen.update(raw=raw, kcounts=kcounts, design=design)
        return real(raw, kcounts, design)

    monkeypatch.setattr(world.B, "boundary_problems", spy)
    world.build()
    rows = list(csv.DictReader(io.StringIO(seen["raw"].decode())))
    rows[0]["half"] = "other" if rows[0]["half"] == "more" else "more"
    with pytest.raises(world.B.CheckFailed, match="R9"):
        real(world.B.S.csv_bytes(list(rows[0]), rows), seen["kcounts"], seen["design"])
    rows = list(csv.DictReader(io.StringIO(seen["raw"].decode())))
    with pytest.raises(world.B.CheckFailed, match="R9.*repeated"):
        real(world.B.S.csv_bytes(list(rows[0]), rows + rows[:1]), seen["kcounts"],
             seen["design"])


def test_a_place_whose_offsets_are_all_undefined(world, monkeypatch):
    """Its summary row says so rather than failing or inventing a value."""
    monkeypatch.setattr(world.B, "phase_correlation",
                        lambda moving, ref, factor=100: {"undefined": "constant"})
    world.build()
    rows = list(csv.DictReader(open(world.runs / "offsets.csv")))
    place = [r for r in rows if r["summary"] == "place"]
    assert place and all(r["frames"] == "0" and r["east_m"] == "null" for r in place)


# more negative tests

def shifted_columns(cc):
    """The column indices with the first column after an edge taken one west."""
    cc = np.array(cc)
    col = int(np.flatnonzero(np.diff(cc[0]) > 0)[0]) + 1
    cc[:, col] -= 1
    return cc


def test_r6_a_cached_classification_placement_the_oracle_never_sees(world, monkeypatch):
    """The fault is confined to the placement the primary caches and gathers
    with; the oracle and the check module are untouched. R6 compares the cached placement
    itself, before any value, so equal values on the misplaced cells can't hide it."""
    real = world.B.S.classes_on_grid

    def cached_wrong(arr, t, grid, cache):
        key = (tuple(t)[:6], arr.shape)
        if key not in cache:
            rr, cc, inside = world.B.S.containing(grid, t, arr.shape)
            cache[key] = (rr, shifted_columns(cc), inside)
        return real(arr, t, grid, cache)

    monkeypatch.setattr(world.B.S, "classes_on_grid", cached_wrong)
    with pytest.raises(world.B.CheckFailed, match="R6.*scl indices"):
        world.build()


def test_r6_a_cached_20_m_band_placement_the_oracle_never_sees(world, monkeypatch):
    """A wrong entry in the primary's band-index cache, put there before the
    frame's values are gathered."""
    real = world.B.frame_values

    def with_wrong_cache(fr, design=world.design):
        for b in fr["bands"].values():
            if b is None:
                continue
            for name, (t, shape) in b["grids"].items():
                if t.a == 20:
                    key = (tuple(t)[:6], shape)
                    if key not in fr["index_cache"]:
                        rr, cc, inside = world.B.S.containing(fr["grid"], t, shape)
                        fr["index_cache"][key] = (rr, shifted_columns(cc), inside)
        return real(fr, design)

    monkeypatch.setattr(world.B, "frame_values", with_wrong_cache)
    with pytest.raises(world.B.CheckFailed, match="R6.*B0[5-8]|R6.*B8A|R6.*B1[12]"):
        world.build()


def unread_instead(world):
    """One read item's ten rows replaced by one "unread" row, bands.csv rebound to the fetch's
    audit: an external review's probe."""
    rows = list(csv.DictReader(open(world.runs / "bands.csv")))
    iid = next(r["item_id"] for r in rows if r["status"] in ("read", "verified"))
    first = next(r for r in rows if r["item_id"] == iid)
    keep = [r for r in rows if r["item_id"] != iid]
    keep.append({**{k: "" for k in first}, **{k: first[k] for k in first
                                              if k not in world.B.FIELDS and k != "reason"},
                 "status": "unread", "reason": world.B.F.UNREAD})
    rebind_bands(world, keep)
    return iid


@pytest.mark.parametrize("check_inputs", [True, False])
def test_r2_an_item_strict_clear_at_a_fusion_pixel_recorded_unread(world, check_inputs):
    """The input check, as the build, decodes every kept item's classification
    before it passes R2."""
    iid = unread_instead(world)
    with pytest.raises(world.B.CheckFailed, match=f"R2.*{iid}: unread, but strict clear"):
        world.build(check_inputs=check_inputs)


@pytest.mark.parametrize("change", ["altered", "absent"])
def test_r2_a_classification_window_altered_or_absent_in_the_input_check(world, change):
    items = list(csv.DictReader(open(world.out / "items.csv")))
    row = world.B.S.kept_rows(items, W.CUBE)[0]
    p = world.store / row["path"]
    if change == "altered":
        raw = bytearray(p.read_bytes())
        raw[-1] ^= 1
        p.write_bytes(bytes(raw))
    else:
        p.unlink()
    with pytest.raises(world.B.CheckFailed, match="R2"):
        world.build(check_inputs=True)


# after G1 code: the real grids' rounding error (Slurm job 4301305)

# the four places' Fusion origins as stored, rounding error included (as the count's tests have
# them), and the columns and rows whose centres lie on a 10 m and a 20 m edge, the plan's EDGES
REAL_ORIGINS = {
    "6466_3380_13": (418_618.4999999923, 3_317_725.4999999986),
    "6730_3430_13": (377_968.49999993446, 3_105_169.499999993),
    "6813_3313_13": (725_980.500001167, 3_598_654.499999309),
    "7026_3201_13": (478_927.50000000134, 4_045_951.500000001),
}


@pytest.mark.parametrize("cube", sorted(REAL_ORIGINS))
@pytest.mark.parametrize("s", [10, 20])
def test_the_oracle_and_the_edge_counts_on_the_four_real_grids(cube, s):
    """The build stopped at R6 on Renshou's real grid: the oracle and the build's edge counts took
    the stored transforms' rounding error as exact, so no centre lay on an edge. Read to the
    millimetre, as the rule reads them, both give the plan's edges, and the oracle's indices are
    containing()'s at every column and row."""
    import math
    M = W.modules()
    B, K, S = M.build, M.check, M.build.S
    left, top = REAL_ORIGINS[cube]
    wc, wf = math.floor(left / s) * s, math.ceil(top / s) * s
    shape = (math.ceil((wf - top + 3072) / s) + 1, math.ceil((left + 3072 - wc) / s) + 1)
    grid = S.Grid(cube="x", epsg=32650, width=1024, height=1024,
                  transform=(3.0, 0.0, left, 0.0, -3.0, top), bounds=(), corners=(), bbox=(),
                  path="", sha256="")
    t = B.Affine(float(s), 0.0, float(wc), 0.0, -float(s), float(wf))
    rr, cc, inside = S.containing(grid, t, shape)
    assert inside.all()
    assert np.array_equal(K.oracle_indices(left, 3.0, 1024, wc, s, "x"), cc[0])
    assert np.array_equal(K.oracle_indices(top, -3.0, 1024, wf, s, "y"), rr[:, 0])
    want = dict(zip((10, 20), M.design.EDGES[cube]))[s]
    assert (K.on_edges(left, 3.0, 1024, wc, s), K.on_edges(top, -3.0, 1024, wf, s)) == want
    assert (int(B.edge_flags(left, 3.0, 1024, wc, s).sum()),
            int(B.edge_flags(top, -3.0, 1024, wf, s).sum())) == want
    # taken exactly, the rounding error would move every centre off its edge
    exact = sum(((Fraction(left) + (2 * i + 1) * Fraction(3, 2) - wc) / s).denominator == 1
                for i in range(1024))
    assert exact != want[0]


def test_a_transform_value_further_than_0_1_mm_from_a_millimetre_stops_the_oracle():
    K = W.modules().check
    assert K.to_millimetre(418_618.4999999923) == Fraction(837_237, 2)
    with pytest.raises(ValueError, match="0.1 mm"):
        K.to_millimetre(418_618.4997)


# amendment 2: DN 0 is no data for its band

def test_r5_dn_0_leaves_a_view_out_of_that_band_only():
    """The check module's composite at Sentinel-2's pixels: a DN of 0 is left out of its band's
    median, the view's other bands and the view counts are kept, and a pixel whose only view in
    a band is 0 holds 0 there."""
    K = W.modules().check
    scl = [np.full((2, 2), 4, np.uint8), np.full((2, 2), 4, np.uint8)]
    b02 = [np.full((4, 4), 2000, np.uint16), np.full((4, 4), 3000, np.uint16)]
    b02[0][0, 0] = 0                                  # one view's B02 is no data
    b02[0][3, 3] = 0
    b02[1][3, 3] = 0                                  # both views' B02 are no data
    b05 = [np.full((2, 2), 2500, np.uint16), np.full((2, 2), 3500, np.uint16)]
    out = K.composite_native(scl, (0.0, 40.0), {"B02": b02, "B05": b05},
                             {"B02": (0.0, 40.0), "B05": (0.0, 40.0)}, [5, 10],
                             [{"B02": -1000, "B05": -1000}] * 2, [10_000, 10_000],
                             {"B02": 10, "B05": 20})
    v02, n02, _ = out["B02"]
    v05, n05, _ = out["B05"]
    assert (n02 == 2).all() and (n05 == 2).all()
    assert v02[0, 0] == (3000 - 1000) / 10_000                     # the other view alone
    assert v02[1, 1] == ((2000 - 1000) / 10_000 + (3000 - 1000) / 10_000) / 2
    assert v02[3, 3] == 0.0
    assert np.allclose(v05, ((2500 - 1000) / 10_000 + (3500 - 1000) / 10_000) / 2)


def rewrite_band(world, band, value):
    """Every non-zero DN of one read item's band set to value, its stored file, tags and
    bands.csv rows bound again."""
    F, S = world.B.F, world.B.S
    rows = list(csv.DictReader(open(world.runs / "bands.csv")))
    row = next(r for r in rows if r["band"] == band and r["status"] in ("read", "verified"))
    path = world.store / row["path"]
    stored = F.stored_bands(path.read_bytes())
    arrays = [b["array"].copy() for b in stored]
    tags = [dict(b["tags"]) for b in stored]
    k = next(j for j, tg in enumerate(tags) if tg.get("BAND") == band)
    arrays[k] = np.where(arrays[k] > 0, value, 0).astype(np.uint16)
    tags[k]["WINDOW_SHA256"] = F.array_sha256(arrays[k])
    raw = F.bands_tif(arrays, stored[k]["transform"], stored[k]["epsg"], tags)
    path.write_bytes(raw)
    for r in rows:
        if r["item_id"] == row["item_id"] and r["path"] == row["path"]:
            r["file_sha256"] = S.sha256_bytes(raw)
            if r["band"] == band:
                r["window_sha256"] = tags[k]["WINDOW_SHA256"]
    rebind_bands(world, rows)
    return row["cube"]


def test_r5_an_item_s_band_all_dn_0_builds_and_is_recorded(world):
    """Amendment 2 end to end: both implementations leave the item's B02 out, the build passes
    every check, and its audit records the views left out."""
    cube = rewrite_band(world, "B02", 0)
    audit = world.build()
    got = audit["dn0_views_left_out_and_pixels_with_none"]
    assert set(got) == {f"{cube} B02"} and got[f"{cube} B02"][0] > 0


def test_r5_a_dn_above_32767_still_stops_the_build(world):
    rewrite_band(world, "B02", 40_000)
    with pytest.raises(world.B.CheckFailed, match="R5.*above 32,767"):
        world.build()
