"""The real-days post's build: the composites against a direct computation, and each of R1 to R7
failing on a broken input, with nothing written."""
from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

import real_days_fixtures as F

D, B = F.modules()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("world")
    design = F.small_design()
    data = F.make_data(design)
    F.write_dataset(base / "den", design, data)
    refs = F.write_references(base / "refs", design, data)
    return base, F.fitted(design, data), data, refs


def run(world, tmp_path, design=None, refs=None, **kw):
    base, d, _, r = world
    return B.build(design or d, base / "den", tmp_path / "store", tmp_path / "runs",
                   refs or r, git=None, log=lambda *a: None, **kw)


def nothing_written(tmp_path):
    runs = tmp_path / "runs"
    assert not (tmp_path / "store").exists()
    assert not runs.exists() or not any(runs.iterdir())
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".store")]


# the composite

def test_composite_on_reference_arrays():
    # days x pixels: fully actual, and red on disk (band 2); blue (band 0) is ten times red
    fa = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 1]], bool)[:, None]
    red = np.array([[5, 7, 6, 1], [8, 1, 2, 2], [4, 9, 9, 9], [3, 2, 4, 3]])
    v = np.zeros((4, 4, 1, 4), np.int16)
    v[:, 2, 0], v[:, 0, 0] = red, 10 * red
    vals, mask, k = B.composite(v, fa)
    # pixel 0: 5, 8, 4; pixel 1: 7, 1, 2; pixel 2: 6; pixel 3: 1, 3, an even count
    assert k.tolist() == [[3, 3, 1, 2]] and mask.tolist() == [[1, 1, 1, 1]]
    assert vals[0, 0].tolist() == [5.0, 2.0, 6.0, 2.0]
    assert vals[2, 0].tolist() == [50.0, 20.0, 60.0, 20.0]
    assert not vals[[1, 3]].any()
    vals, mask, _ = B.composite(v, np.zeros_like(fa))
    assert not vals.any() and not mask.any()


def test_composite_against_numpy_median_and_even_counts_mean_the_middle_two():
    rng = np.random.default_rng(1)
    sr = rng.integers(-5, 12000, (30, 4, 12, 12)).astype(np.int16)
    fa = rng.random((30, 12, 12)) < rng.random((1, 12, 12))
    vals, mask, k = B.composite(sr, fa)
    for r in range(12):
        for c in range(12):
            use = fa[:, r, c]
            if not use.any():
                assert mask[r, c] == 0 and not vals[:, r, c].any()
                continue
            want = np.median(sr[use][:, [2, 1, 0, 3], r, c].astype(np.float64), axis=0)
            assert vals[:, r, c].astype(np.float64).tolist() == want.tolist()
    assert ((k % 2 == 0) & (k > 0)).any() and ((k % 2 == 1) & (k > 1)).any()


@pytest.mark.parametrize("broken", ["one day", "non-actual day", "permuted", "upper middle",
                                    "mask"])
def test_r4_independent_check_catches_a_wrong_composite(broken):
    rng = np.random.default_rng(2)
    sr = rng.integers(1, 9000, (30, 4, 10, 10)).astype(np.int16)
    qa = np.stack([np.where(rng.random((30, 10, 10)) < 0.4, 1, 100),
                   np.zeros((30, 10, 10)), np.ones((30, 10, 10))], axis=1).astype(np.int16)
    fa = B.fully_actual(qa)
    vals, mask, k = B.composite(sr, fa)
    assert B.independent_check(sr, qa, vals, mask, (0, 0, 0, 0)) == []
    r, c = np.argwhere((k % 2 == 0) & (k > 0))[0]
    if broken == "one day":
        t = np.flatnonzero(fa[:, r, c])[0]
        vals[:, r, c] = sr[t, [2, 1, 0, 3], r, c]
    elif broken == "non-actual day":
        fa2 = fa.copy()
        fa2[np.flatnonzero(~fa[:, r, c])[0], r, c] = True
        vals, mask, _ = B.composite(sr, fa2)
    elif broken == "permuted":
        vals = vals[:, ::-1, :].copy()
    elif broken == "upper middle":
        v = np.sort(sr[fa[:, r, c]][:, 2, r, c])
        vals[0, r, c] = v[len(v) // 2]
    else:
        mask[r, c] = 0
    assert B.independent_check(sr, qa, vals, mask, (0, 0, 0, 0))


def test_r4_a_mask_other_than_0_and_1_anywhere():
    rng = np.random.default_rng(3)
    sr = rng.integers(1, 9000, (30, 4, 80, 80)).astype(np.int16)
    qa = np.stack([np.where(rng.random((30, 80, 80)) < 0.4, 1, 100),
                   np.zeros((30, 80, 80)), np.ones((30, 80, 80))], axis=1).astype(np.int16)
    vals, mask, _ = B.composite(sr, B.fully_actual(qa))
    assert B.independent_check(sr, qa, vals, mask, (0, 0, 0, 0)) == []
    covered = np.flatnonzero(mask.ravel())
    sampled = set(np.random.default_rng((0, 0, 0, 0)).choice(mask.size, D.R4_SAMPLE,
                                                             replace=False).tolist())
    p = next(int(i) for i in covered if int(i) not in sampled)
    bad = mask.copy()
    bad.ravel()[p] = 2
    assert B.independent_check(sr, qa, vals, bad, (0, 0, 0, 0))
    assert B.independent_check(sr, qa, vals, mask.astype(bool), (0, 0, 0, 0))


# the build

def test_build_matches_a_direct_computation(world, tmp_path):
    base, design, data, _ = world
    audit = run(world, tmp_path)
    for p in design.places:
        for day in design.label_dates:
            got = B.load_frame(tmp_path / "store" / f"{p.cube}_{day.isoformat()}.npz")
            want_v, want_m = F.direct_composite(design, data, p.cube, day)
            assert got["composites"].dtype == np.float32
            assert got["composites"].astype(np.float64).tolist() == want_v.tolist()
            assert got["masks"].tolist() == want_m.tolist()
            t = design.days.index(day)
            assert np.array_equal(got["label_sr"], data.sr[p.cube][t])
            lab = got["label"]
            raw = data.label[(p.cube, day)]
            assert lab[7, 7] == D.IGNORE and lab[6, 6] == D.IGNORE
            assert design.classes[lab[0, 4]] == F.CLASS_BANDS[int(np.argmax(raw[:, 0, 4]))]
    lines = (tmp_path / "runs" / "composites.sha256").read_text().splitlines()
    assert len(lines) == design.n_frames
    inputs = (tmp_path / "runs" / "inputs.sha256").read_text().splitlines()
    assert len(inputs) == 2 * design.n_days * len(design.places) + design.n_frames
    assert audit["checks"] == {f"R{i}": "passed" for i in range(1, 8)}
    assert audit["totals"]["quarters"] == design.n_quarters


def test_r3_records_the_days_and_the_latest_fully_actual_day(world, tmp_path):
    _, design, data, _ = world
    audit = run(world, tmp_path)
    f = audit["frames"][0]
    day = dt.date.fromisoformat(f["date"])
    for blk, rec in zip(design.blocks, f["blocks"]):
        days = design.block_days(day, blk)
        assert (rec["first_day"], rec["last_day"]) == (days[0].isoformat(), days[-1].isoformat())
        idx = [design.days.index(d) for d in days]
        used = [d for d, t in zip(days, idx) if (data.qa[f["cube"]][t, 0] == 1).any()]
        assert rec["latest_fully_actual_day"] == used[-1].isoformat()
        b, a = blk[1], blk[0]
        assert rec["dates"] == [(day - dt.timedelta(days=k)).isoformat()
                                for k in range(b, a - 1, -1)]


def test_range_counts_and_coverage_by_class_match_a_direct_count(world, tmp_path):
    _, design, data, _ = world
    audit = run(world, tmp_path)
    below = above = 0
    for p in design.places:
        for day in design.label_dates:
            for blk in design.blocks:
                idx = [design.days.index(d) for d in design.block_days(day, blk)]
                fa = data.qa[p.cube][idx, 0] == 1
                v = data.sr[p.cube][idx]
                below += int(((v < 1) & fa[:, None]).sum())
                above += int(((v > 10000) & fa[:, None]).sum())
    h = audit["range_totals"]["history"]
    assert sum(x["below"] for x in h.values()) == below
    assert sum(x["above"] for x in h.values()) == above
    rows = list(csv.DictReader(open(tmp_path / "runs" / "coverage_by_class.csv")))
    assert len(rows) == 3 * 5
    n_true = sum(int(r["n_true"]) for r in rows if r["block"] == "1-30")
    want = sum(int((B.load_frame(f)["label"] != D.IGNORE).sum())
               for f in (tmp_path / "store").iterdir())
    assert n_true == want


def test_the_composites_store_hashes_check_and_a_rebuild_gives_the_same_bytes(world, tmp_path):
    run(world, tmp_path)
    first = (tmp_path / "runs" / "composites.sha256").read_text()
    for line in first.splitlines():
        h, name = line.split("  ")
        assert B.sha256(tmp_path / "store" / name) == h
    again = tmp_path / "again"
    again.mkdir()
    run(world, again)
    assert (again / "runs" / "composites.sha256").read_text() == first


def test_the_build_refuses_existing_outputs_and_a_dirty_tree(world, tmp_path):
    run(world, tmp_path)
    with pytest.raises(B.CheckFailed, match="outputs"):
        run(world, tmp_path)
    other = tmp_path / "again"
    other.mkdir()
    base, d, _, r = world
    with pytest.raises(B.CheckFailed, match="commit"):
        B.build(d, base / "den", other / "store", other / "runs", r,
                git=lambda: {"commit": "abc", "clean": False}, log=lambda *a: None)
    nothing_written(other)


def edit(world, tmp_path, rel, change):
    """A copy of the dataset with one file rewritten."""
    import shutil
    base = world[0]
    den = tmp_path / "den"
    shutil.copytree(base / "den", den)
    change(den / rel if rel else den)
    return den


def first_day_path(world, product="PF-QA", day=None):
    _, design, _, _ = world
    p = design.places[0]
    day = day or design.days[10]
    return F.sr_path(Path("."), p.cube, day, product).relative_to(".")


def rewrite(path, a, **change):
    with F.rasterio.open(path) as s:
        epsg = s.crs.to_epsg()
    path.unlink()
    F.write_tif(path, a, epsg, **change)


def build_on(world, tmp_path, den, design=None, refs=None):
    _, d, _, r = world
    out = tmp_path / "out"
    try:
        return B.build(design or d, den, out / "store", out / "runs", refs or r, git=None,
                       log=lambda *a: None)
    finally:
        if not (out / "store").exists():
            assert not (out / "runs").exists() or not any((out / "runs").iterdir())


def qa_of(world, t=10):
    _, d, data, _ = world
    q = np.zeros((9, F.TILE, F.TILE), np.int16)
    q[:3] = data.qa[d.places[0].cube][t]
    return q


R1_CASES = {
    "missing day": lambda p, w: p.unlink(),
    "duplicate day": lambda p, w: p.with_name(p.stem.replace("-", "_") + ".tif").write_bytes(
        p.read_bytes()),
    "unreadable": lambda p, w: p.write_bytes(b"not a tiff"),
    "3 bands": lambda p, w: rewrite(p, qa_of(w)[:3], nodata=-1000),
    "float32": lambda p, w: rewrite(p, qa_of(w).astype(np.float32), nodata=-1000),
    "1023 pixels": lambda p, w: rewrite(p, qa_of(w)[:, :15, :], nodata=-1000),
    "other CRS": lambda p, w: rewrite(p, qa_of(w), nodata=-1000, crs="EPSG:4326"),
    "no nodata": lambda p, w: rewrite(p, qa_of(w)),
}


@pytest.mark.parametrize("case", list(R1_CASES))
def test_r1_files_and_headers(world, tmp_path, case):
    rel = first_day_path(world)
    den = edit(world, tmp_path, rel, lambda p: R1_CASES[case](p, world))
    with pytest.raises(B.CheckFailed) as e:
        build_on(world, tmp_path, den)
    assert e.value.check == "R1"


@pytest.mark.parametrize("layer,value", [(0, 0), (0, 101), (1, 901), (1, -901), (2, 0), (2, 8),
                                         (0, -1000), (1, -1000), (2, -1000)])
def test_r1_codes(world, tmp_path, layer, value):
    rel = first_day_path(world)

    def change(p):
        q = qa_of(world)
        q[layer, 3, 3] = value
        rewrite(p, q, nodata=-1000)
    den = edit(world, tmp_path, rel, change)
    with pytest.raises(B.CheckFailed) as e:
        build_on(world, tmp_path, den)
    assert e.value.check == "R1"


def test_r1_pf_sr_bands(world, tmp_path):
    rel = first_day_path(world, "PF-SR")
    den = edit(world, tmp_path, rel,
               lambda p: rewrite(p, np.zeros((3, F.TILE, F.TILE), np.int16)))
    with pytest.raises(B.CheckFailed) as e:
        build_on(world, tmp_path, den)
    assert e.value.check == "R1"


def label_path(world, den):
    _, d, _, _ = world
    p, day = d.places[0], d.label_dates[0]
    return den / "planet" / "labels" / F.AOI[p.cube] / "Labels" / "Raster" / f"{day:%Y_%m_%d}.tif"


@pytest.mark.parametrize("case", ["6 bands", "value 128", "other transform", "missing"])
def test_r2_labels(world, tmp_path, case):
    _, d, data, _ = world
    raw = data.label[(d.places[0].cube, d.label_dates[0])].copy()

    def change(den):
        p = label_path(world, den)
        if case == "missing":
            p.unlink()
        elif case == "6 bands":
            rewrite(p, raw[:6])
        elif case == "value 128":
            raw[0, 0, 0] = 128
            rewrite(p, raw)
        else:
            rewrite(p, raw, transform=F.Affine(3.0, 0.0, 5e5 + 3, 0.0, -3.0, 3.3e6))
    den = edit(world, tmp_path, None, change)
    with pytest.raises(B.CheckFailed) as e:
        build_on(world, tmp_path, den)
    assert e.value.check == "R2"


def test_r3_a_block_one_day_off(world, tmp_path, monkeypatch):
    _, d, _, _ = world

    class Off(type(d)):
        def block_days(self, day, block):
            a, b = block
            return tuple(day - dt.timedelta(days=k) for k in range(b - 1, a - 2, -1))

        @property
        def days(self):
            return d.days
    off = Off(**{f.name: getattr(d, f.name) for f in dataclasses.fields(d)})
    with pytest.raises(B.CheckFailed) as e:
        run(world, tmp_path, design=off)
    assert e.value.check == "R3"
    nothing_written(tmp_path)


def test_r3_two_blocks_swapped(world, tmp_path):
    """The union of the three blocks is unchanged, so only the dates of each block show it."""
    _, d, _, _ = world

    class Swap(type(d)):
        def block_days(self, day, block):
            other = {(1, 30): (31, 60), (31, 60): (1, 30)}.get(tuple(block), tuple(block))
            return super().block_days(day, other)

        @property
        def days(self):
            return d.days
    swap = Swap(**{f.name: getattr(d, f.name) for f in dataclasses.fields(d)})
    with pytest.raises(B.CheckFailed) as e:
        run(world, tmp_path, design=swap)
    assert e.value.check == "R3"
    nothing_written(tmp_path)


def test_r12_the_audit_records_the_bytes_of_the_references_read(world, tmp_path):
    _, _, _, refs = world
    audit = run(world, tmp_path)
    want = {k: B.sha256(p) for k, p in refs.items()}
    want["screen_result"] = B.sha256(D.SCREEN)
    assert audit["references"] == want
    files = audit["code"]["files"]
    assert {"src/geoaiwatch/config.py", "src/geoaiwatch/labels.py"} <= set(files)


def test_the_screen_is_checked_against_the_design(world, tmp_path):
    _, d, _, _ = world
    screen = json.loads(D.SCREEN.read_text())
    assert B.screen_check(d, D.SCREEN) == B.sha256(D.SCREEN)
    for change in ({"retained_classes": screen["retained_classes"][::-1]},
                   {"eligible_aois": screen["eligible_aois"][2:]}):
        p = tmp_path / f"screen_{len(list(tmp_path.iterdir()))}.json"
        p.write_text(json.dumps({**screen, **change}))
        with pytest.raises(B.CheckFailed, match="R2"):
            B.screen_check(d, p)


def edited_refs(world, tmp_path, name, change):
    _, _, _, refs = world
    rows = list(csv.DictReader(open(refs[name])))
    rows = change(rows)
    out = dict(refs)
    out[name] = tmp_path / f"{name}.csv"
    with open(out[name], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return out


def bump(key, col, by=1):
    def change(rows):
        rows[0][col] = str(int(rows[0][col]) + by) if by else \
            ("false" if rows[0][col] == "true" else "true")
        return rows
    return change


def shift_one(rows):
    """One pixel of the first row moved to one block fewer, every count staying a count."""
    r = rows[0]
    j = next(j for j in (1, 2, 3) if int(r[f"n_blocks_{j}"]) > 0)
    rows[0] = {**r, f"n_blocks_{j - 1}": str(int(r[f"n_blocks_{j - 1}"]) + 1),
               f"n_blocks_{j}": str(int(r[f"n_blocks_{j}"]) - 1)}
    return rows


@pytest.mark.parametrize("name,change,check", [
    ("windows", bump(0, "n_covered"), "R5"),
    ("block_coverage", lambda rows: shift_one(rows), "R5"),
    ("label_cells", bump(0, "l1_all_100", by=0), "R6"),
    ("label_cells", lambda rows: rows[1:], "R6"),
    ("label_cells", lambda rows: rows + rows[:1], "R6"),
    ("windows", lambda rows: rows[1:], "R6"),
    ("label_cells", lambda rows: rows + [{**rows[0], "quarter": "XX"}], "R6"),
    ("label_cells", lambda rows: [{**rows[0], "l1_all_1": "yes"}] + rows[1:], "R6"),
    ("block_coverage", lambda rows: [{**rows[0], "n_blocks_0": "-1"}] + rows[1:], "R6"),
    ("windows", lambda rows: rows + [{**rows[0], "window": "days_x"}], "R6"),
    ("windows", lambda rows: [{**rows[0], "n_covered": ""}] + rows[1:], "R6"),
    ("windows", lambda rows: [{**rows[0], "complete": "yes"}] + rows[1:], "R6"),
    ("windows", lambda rows: [{**rows[0], "complete": "false"}] + rows[1:], "R6"),
])
def test_r5_r6_against_the_reference_tables(world, tmp_path, name, change, check):
    refs = edited_refs(world, tmp_path, name, change)
    with pytest.raises(B.CheckFailed) as e:
        run(world, tmp_path, refs=refs)
    assert e.value.check == check
    nothing_written(tmp_path)


def test_the_gap_filling_posts_other_dates_and_windows_are_left_aside(world, tmp_path):
    """Its earlier label dates' windows are incomplete there, with their counts empty."""
    def more(rows):
        extra = [{**r, "date": "2018-01-01", "complete": "false", "n_pixels": "",
                  "n_covered": ""} for r in rows if r["date"] == rows[0]["date"]]
        return rows + extra + [{**rows[0], "window": "nested_15"}]
    refs = edited_refs(world, tmp_path, "windows", more)
    assert run(world, tmp_path, refs=refs)["checks"]["R6"] == "passed"


def test_r6_totals_against_the_design(world, tmp_path):
    _, d, _, _ = world
    wrong = dataclasses.replace(d, n_covered_all=d.n_covered_all + 1)
    with pytest.raises(B.CheckFailed, match="R6"):
        run(world, tmp_path, design=wrong)
    nothing_written(tmp_path)


def test_r7_a_class_below_the_floor(world, tmp_path):
    _, d, data, _ = world
    least = min(int(np.bincount(B.decode_label(data.label[(p.cube, day)], d.classes)
                                [s].ravel(), minlength=256)[:5].min())
                for p in d.places for day in d.label_dates for s in d.slices().values())
    run(world, tmp_path, design=dataclasses.replace(d, min_support=least))
    other = tmp_path / "again"
    other.mkdir()
    with pytest.raises(B.CheckFailed) as e:
        run(world, other, design=dataclasses.replace(d, min_support=least + 1))
    assert e.value.check == "R7"
    nothing_written(other)


def test_decode_label_agrees_with_the_near_infrared_posts_reading(world):
    from geoaiwatch import labels
    _, d, data, _ = world
    raw = data.label[(d.places[0].cube, d.label_dates[0])]
    path = Path(world[0]) / "den" / "planet" / "labels" / F.AOI[d.places[0].cube] / \
        "Labels" / "Raster" / f"{d.label_dates[0]:%Y_%m_%d}.tif"
    want = labels.remap_to_retained(labels.read_label(path, validate=False), list(d.classes))
    assert np.array_equal(B.decode_label(raw, d.classes), want)


def test_check_inputs_passes_and_builds_nothing(world, tmp_path):
    base, d, _, refs = world
    report = B.check_inputs(d, base / "den", tmp_path / "smoke", refs, log=lambda *a: None)
    assert report["result"] == "passed", report.get("problems")
    assert set(report["checks"]) == {"R1", "R2", "reference tables"}
    assert json.loads((tmp_path / "smoke" / "input_check.json").read_text())["result"] == "passed"
    assert [p.name for p in tmp_path.iterdir()] == ["smoke"]


def test_check_inputs_reports_a_failure(world, tmp_path):
    rel = first_day_path(world)
    den = edit(world, tmp_path, rel, lambda p: p.unlink())
    report = B.check_inputs(world[1], den, tmp_path / "smoke", world[3], log=lambda *a: None)
    assert report["result"] == "R1 failed"


def test_plan_state(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "PLAN", tmp_path / "plan.json")
    monkeypatch.setattr(D, "AMENDMENTS", tmp_path / "amendments.json")
    assert B.plan_state() == {"plan": "absent", "amendments": "absent"}
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(B.CheckFailed, match="plan"):
        B.plan_state()


def test_the_real_reference_tables_give_the_designs_totals():
    if not all(p.exists() for p in D.REFERENCES.values()):
        pytest.skip("the gap-filling post's tables are absent")
    refs, hashes = B.references(D.DESIGN, D.REFERENCES)
    assert set(hashes) == {"windows", "block_coverage", "label_cells"}
    assert B.reference_totals(D.DESIGN, refs) == {
        "quarters": 336, "covered_all": 269, "fully_actual": 60, "entirely_filled": 211,
        "other": 65}


def test_the_full_calendar(tmp_path):
    design = F.small_design(places=4, last=D.LABEL_LAST)
    assert design.days == D.DESIGN.days and len(design.days) == D.DAYS_READ
    data = F.make_data(design, seed=3)
    F.write_dataset(tmp_path / "den", design, data)
    refs = F.write_references(tmp_path / "refs", design, data)
    design = F.fitted(design, data)
    audit = B.build(design, tmp_path / "den", tmp_path / "store", tmp_path / "runs", refs,
                    git=None, log=lambda *a: None)
    assert len(audit["frames"]) == 84
    for p in design.places[:1]:
        for day in design.label_dates[::7]:
            want_v, want_m = F.direct_composite(design, data, p.cube, day)
            got = B.load_frame(tmp_path / "store" / f"{p.cube}_{day.isoformat()}.npz")
            assert got["composites"].astype(np.float64).tolist() == want_v.tolist()
            assert got["masks"].tolist() == want_m.tolist()
