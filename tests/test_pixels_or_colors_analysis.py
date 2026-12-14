"""Post 4's analysis: the estimands against slow references computed from the records, the
identities, the judging rule, and R12, R13 and R14 failing on broken runs and records. Twelve
synthetic run records at the plan's size, made here; no model is trained."""
from __future__ import annotations

import importlib
import json
import shutil
from fractions import Fraction

import numpy as np
import pytest

pytest.importorskip("rasterio")
import pixels_or_colors_fixtures as W  # noqa: E402

M = W.modules()
D, S, B = M.design, M.S, M.build
A = importlib.import_module("pixels_or_colors_analysis")
CheckFailed = S.CheckFailed
CLASSES = list(D.CLASSES)
KEYS = A.layout_keys()
ACCURACY = {"F3": 0.80, "F10": 0.74, "F3+S4": 0.82, "F10+S4": 0.79, "F3+S10": 0.85,
            "F10+S10": 0.84}
# the counted path where the plan is present, a reproduction in the public copy, as the build's
COUNTED = W.PLAN_PRESENT
# quarters covered within 30 days, by place (rows) and fold (columns): both margins the plan's
COVERED_30 = [[10, 10, 8, 10], [10, 10, 9, 10], [10, 12, 12, 16], [5, 8, 4, 12]]
EDGE_LOSS = {"F3": 0.05, "F10": 0.15, "F3+S4": 0.05, "F10+S4": 0.12, "F3+S10": 0.05,
             "F10+S10": 0.10}


def scores(cm):
    tp = np.diag(cm).astype(float)
    sup, prd = cm.sum(1).astype(float), cm.sum(0).astype(float)
    union = sup + prd - tp
    iou = [float(t / u) if s > 0 and u > 0 else None for t, s, u in zip(tp, sup, union)]
    miou = float(np.mean(iou)) if None not in iou else None
    return iou, miou


def share(cm):
    return float(np.trace(cm) / cm.sum()) if cm.sum() else None


def predicted(rng, counts, acc):
    out = np.zeros((5, 5), np.int64)
    for k, n in enumerate(counts):
        right = rng.binomial(n, min(max(acc, 0.0), 1.0))
        out[k, k] = right
        out[k, [j for j in range(5) if j != k]] = rng.multinomial(n - right, [0.25] * 4)
    return out


def make_build(runs, refs, rng):
    runs.mkdir(parents=True)
    refs.mkdir(parents=True)
    quarters, wrows, cov = [], [], []
    places = [p.cube for p in D.PLACES]
    covered = {(cube, f): COVERED_30[i][j] for i, cube in enumerate(places)
               for j, f in enumerate(D.FOLDS)}
    for pi, (cube, date) in enumerate(KEYS):
        for q in D.FOLDS:
            bnd = [int(v) for v in rng.integers(200, 3000, 5)]
            inr = [int(v) for v in rng.integers(1100, 20000, 5)]
            if pi == 5 and q == "NE":
                bnd = [0] * 5                          # a quarter without boundary pixels
            quarters.append({"cube": cube, "map_date": date, "quarter": q, "place":
                             [p.cube for p in D.PLACES].index(cube), "bnd": bnd, "inr": inr})
            c30 = covered[(cube, q)] > 0
            covered[(cube, q)] -= c30
            n = 262144
            wrows.append({"cube": cube, "map_date": date, "window_days": "30", "quarter": q,
                          "n_pixels": n, "n_clear_strict": n if c30 else n - 7})
            for k, c in enumerate(CLASSES + ["ignored"]):
                lab = bnd[k] + inr[k] if k < 5 else 5
                cov.append({"cube": cube, "map_date": date, "quarter": q, "class": c,
                            "pixels": lab, "window_30": lab, "window_60": 0, "window_90": 0,
                            "window_none": 0, "by_views": "{}"})
    brows = []
    for q in D.FOLDS:
        mine = [x for x in quarters if x["quarter"] == q]
        mine.sort(key=lambda x: (-Fraction(sum(x["bnd"]), sum(x["bnd"]) + sum(x["inr"])),
                                 x["place"], x["map_date"]))
        for rank, x in enumerate(mine, start=1):
            brows.append({"cube": x["cube"], "map_date": x["map_date"], "quarter": q,
                          **{f"boundary_{c}": x["bnd"][k] for k, c in enumerate(CLASSES)},
                          **{f"interior_{c}": x["inr"][k] for k, c in enumerate(CLASSES)},
                          "share": f"{sum(x['bnd'])}/{sum(x['bnd']) + sum(x['inr'])}",
                          "half": "more" if rank <= 48 else "other", "rank": rank,
                          "ignored_near": 0})
    (runs / "boundary.csv").write_bytes(S.csv_bytes(list(brows[0]), brows))
    (runs / "coverage.csv").write_bytes(S.csv_bytes(list(cov[0]), cov))
    (refs / "windows.csv").write_bytes(S.csv_bytes(list(wrows[0]), wrows))
    (runs / "frames.sha256").write_text("".join(f"{i:064x}  frames/{c}_{d}.npz\n"
                                                for i, (c, d) in enumerate(KEYS)))
    (runs / "inputs.sha256").write_text("0" * 64 + "  planet/x.tif\n")
    (runs / "bands.csv").write_text("cube,item_id\n")
    (runs / "classification_by_class.csv").write_text("cube,label_class\n")
    off = [{"cube": p.cube, "summary": "place", "frames": 3, "east_m": "[0.5, 0.1, 1.0]",
            "north_m": "[-0.2, -1.0, 0.3]"} for p in D.PLACES]
    (runs / "offsets.csv").write_bytes(S.csv_bytes(["cube", "map_date", "summary", "frames",
                                                    "east_m", "north_m"], off))
    build_code = {S.relative(f, D.REPO): S.sha256(f) for f in B.CODE_FILES}
    audit = {"plan_sha256": B.plan_state(), "checks": dict(A.BUILD_CHECKS),
             "records_sha256": {n: S.sha256(runs / n) for n in A.BUILD_RECORDS},
             "references_sha256": {"windows": S.sha256(refs / "windows.csv")},
             "git": {"commit": "b" * 40, "clean": True}, "code_sha256": build_code,
             "range_counts": {"pf_sr_below_1_above_10000": [[0, 0]] * 4}}
    (runs / "build_audit.json").write_bytes(S.json_bytes(audit))
    return {(x["cube"], x["map_date"], x["quarter"]): x for x in quarters}


def make_runs(runs, quarters, rng, reproduction):
    rec_sha = {n: S.sha256(runs / n) for n in A.BUILD_RECORDS}
    audit = json.loads((runs / "build_audit.json").read_text())
    identity = {"build_audit_sha256": S.sha256(runs / "build_audit.json"),
                "inputs_sha256": rec_sha["inputs.sha256"],
                "frames_sha256": rec_sha["frames.sha256"],
                "boundary_sha256": rec_sha["boundary.csv"], "commit": "b" * 40,
                "code_sha256": audit["code_sha256"]}
    frames = {name: h for h, name in (line.split("  ") for line in
                                      (runs / "frames.sha256").read_text().splitlines())}
    files = {S.relative(f, D.REPO): S.sha256(f) for f in A.TRAINING_FILES}
    for f in D.FOLDS:
        for s in D.SEEDS:
            ev = {}
            for ep in D.EVALUATION_EPOCHS:
                ev[str(ep)] = {}
                for arm in D.ARMS:
                    rows = []
                    for cube, date in KEYS:
                        x = quarters[(cube, date, f)]
                        a = ACCURACY[arm] - 0.02 * (120 - ep) / 100
                        b = predicted(rng, x["bnd"], a - EDGE_LOSS[arm])
                        i = predicted(rng, x["inr"], a)
                        q = b + i
                        iou, miou = scores(q)
                        rows.append({"cube": cube, "date": date, "quarter": f,
                                     "labelled": q.sum(1).tolist(), "confusion": q.tolist(),
                                     "iou": dict(zip(CLASSES, iou)), "miou": miou,
                                     "confusion_boundary": b.tolist(),
                                     "confusion_interior": i.tolist(),
                                     "share_boundary": share(b), "share_interior": share(i)})
                    ev[str(ep)][arm] = rows
            rec = {"fold": f, "seed": s, "smoke": False, "settings": dict(A.SETTINGS),
                   "frames": [list(k) for k in KEYS], "n_frames": 96, "frames_sha256": frames,
                   "classes": CLASSES, "arms": {k: list(v) for k, v in D.ARMS.items()},
                   "channels": list(D.CHANNELS), "gpu": "NVIDIA A100-SXM4-80GB",
                   "store_manifest_sha256": rec_sha["frames.sha256"],
                   "inputs_sha256": rec_sha["inputs.sha256"],
                   "boundary_sha256": rec_sha["boundary.csv"], "start_sha256": f"{s:064x}",
                   "checks": dict(A.RUN_CHECKS), "recounted_matrices": 6912, "steps": 5760,
                   "history": [{"epoch": e, "batches": 48} for e in range(1, 121)],
                   "evaluations": ev,
                   "weights": {a: {"sha256": "e" * 64} for a in D.ARMS},
                   "plan_sha256": B.plan_state(), "reproduction": reproduction,
                   "build": identity,
                   "normalization": {
                       z: {"support": [66_355_200 - i for i in range(15)]}
                       for z in ("3 m", "averaged")}
                   | {"check": {"largest_relative_difference": 2e-16, "tolerance": 1e-12}},
                   "nondeterministic_ops": ["upsample_bilinear2d_backward_out_cuda"],
                   "code": {"commit": "d" * 40, "clean": True, "files": files,
                            "launcher": None if reproduction else "f" * 64}}
            (runs / f"{f}_s{s}.json").write_bytes(S.json_bytes(rec))


def make_world(tmp, reproduction=not COUNTED):
    rng = np.random.default_rng(11)
    quarters = make_build(tmp / "runs", tmp / "refs", rng)
    make_runs(tmp / "runs", quarters, rng, reproduction)
    return tmp


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("analysis"))


@pytest.fixture
def world(base, tmp_path):
    for n in ("runs", "refs"):
        shutil.copytree(base / n, tmp_path / n)
    return tmp_path


def CLEAN():
    return {"commit": "d" * 40, "clean": True}


def analyse(world, **kw):
    mode = {"git": CLEAN, "require_plan": True, "tracked": lambda p: []} if COUNTED else {
        "git": None, "require_plan": False}
    kw = {**mode, "windows": world / "refs" / "windows.csv", "log": lambda *a: None, **kw}
    return A.analyse(world / "runs", world / "out", **kw)


@pytest.fixture(scope="module")
def done(base, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("done")
    for n in ("runs", "refs"):
        shutil.copytree(base / n, tmp / n)
    res = analyse(tmp)
    res["runs"] = {(f, s): json.loads((tmp / "runs" / f"{f}_s{s}.json").read_text())
                   for f in D.FOLDS for s in D.SEEDS}
    res["tmp"] = tmp
    return res


def by_quarter(runs, arm, ep, f, cube, date, what):
    out = []
    for s in D.SEEDS:
        x = next(r for r in runs[(f, s)]["evaluations"][str(ep)][arm]
                 if (r["cube"], r["date"]) == (cube, date))
        out.append(what(x))
    return out


def slow(runs, combo, what, ep=120, keys=None):
    """The headline the plan defines, by plain loops: within each quarter and seed, then the
    seeds, the quarters of a fold equally, the folds equally."""
    folds = []
    for f in D.FOLDS:
        vals = []
        for cube, date in KEYS:
            if keys is not None and (f, cube, date) not in keys:
                continue
            per = [by_quarter(runs, a, ep, f, cube, date, what) for a in combo]
            if any(v is None for p in per for v in p):
                continue
            vals.append(sum(sum(w * p[s] for w, p in zip(combo.values(), per))
                            for s in range(3)) / 3)
        folds.append(sum(vals) / len(vals))
    return sum(folds) / 4, folds


# the estimands against plain loops

def test_the_outputs_are_written_and_every_check_passed(done):
    out = done["tmp"] / "out"
    assert sorted(p.name for p in out.iterdir()) == sorted(A.OUTPUTS)
    audit = json.loads((out / "audit.json").read_text())
    assert audit["checks"]["R12"] == audit["checks"]["R13"] == "passed"
    assert (audit["checks"]["R14"] == "passed") is COUNTED
    assert audit["nondeterministic_ops"] == ["upsample_bilinear2d_backward_out_cuda"]
    assert audit["identities_largest_difference"] <= 1e-12
    assert set(audit["runs_sha256"]) == {f"{f}_s{s}.json" for f in D.FOLDS for s in D.SEEDS}
    rows = (out / "cell_level.csv").read_text().splitlines()
    assert len(rows) == 1 + 12 * 96 * 6 * 4
    assert "Expectations" in (out / "analysis.txt").read_text()


@pytest.mark.parametrize("name", ["primary", "pixels", "colors by pixel size",
                                  "the four bands by pixel size", "arm F10+S4"])
def test_the_contrasts_mious_are_the_plain_loops(done, name):
    combo = {**A.CONTRASTS, **A.LEVELS}[name]
    est = done["results"][("all", "per quarter", 120)][(name, "miou")]
    mean, folds = slow(done["runs"], combo, lambda x: x["miou"])
    assert abs(est["mean"] - mean) <= 1e-12
    assert all(abs(est["folds"][f] - v) <= 1e-12 for f, v in zip(D.FOLDS, folds))
    v = np.array(folds)
    assert abs(est["sd"] - v.std(ddof=1)) <= 1e-12 and est["n_positive"] == int((v > 0).sum())


def test_per_class_iou_and_the_regional_gain_are_the_plain_loops(done):
    est = done["results"][("all", "per quarter", 120)]
    combo = A.CONTRASTS["colors at 10 m"]
    mean, _ = slow(done["runs"], combo, lambda x: x["iou"]["water"])
    assert abs(est[("colors at 10 m", "iou:water")]["mean"] - mean) <= 1e-12
    combo = A.CONTRASTS["pixels"]

    def gain(x):
        if x["share_boundary"] is None or x["share_interior"] is None:
            return None
        return x["share_boundary"] - x["share_interior"]
    mean, _ = slow(done["runs"], combo, gain)
    s = est[("pixels", "regional")]
    assert abs(s["mean"] - mean) <= 1e-12
    assert s["quarters"]["NE"] == 95 and s["left_out"]["NE"] == [" ".join(KEYS[5])]
    assert s["quarters"]["NW"] == 96


def test_the_halves_are_the_plain_loops(done):
    est = done["results"][("all", "per quarter", 120)][("pixels", "halves")]
    info = done["info"]
    diffs = []
    for f in D.FOLDS:
        h = {"more": [], "other": []}
        for cube, date in KEYS:
            v = by_quarter(done["runs"], "F3", 120, f, cube, date, lambda x: x["miou"])
            w = by_quarter(done["runs"], "F10", 120, f, cube, date, lambda x: x["miou"])
            h[info[(cube, date, f)]["half"]].append(sum(a - b for a, b in zip(v, w)) / 3)
        assert len(h["more"]) == len(h["other"]) == 48
        diffs.append(sum(h["more"]) / 48 - sum(h["other"]) / 48)
    assert abs(est["difference"]["mean"] - sum(diffs) / 4) <= 1e-12


def test_the_pooled_sensitivity_is_the_plain_loops(done):
    est = done["results"][("all", "pooled", 120)][("primary", "miou")]
    folds = []
    for f in D.FOLDS:
        per = []
        for s in D.SEEDS:
            m = {}
            for arm in ("F10+S10", "F3+S4"):
                cm = sum(np.array(r["confusion"]) for r in
                         done["runs"][(f, s)]["evaluations"]["120"][arm])
                m[arm] = scores(cm)[1]
            per.append(m["F10+S10"] - m["F3+S4"])
        folds.append(sum(per) / 3)
    assert abs(est["mean"] - sum(folds) / 4) <= 1e-12


def test_the_covered_30_set_keeps_the_counts_the_plan_gives(done):
    est = done["results"][("covered_30", "per quarter", 120)][("primary", "miou")]
    assert est["quarters"] == D.COVERED_30_FOLDS
    keys = {(f, c, d) for (c, d, f), v in done["info"].items() if v["covered_30"]}
    mean, _ = slow(done["runs"], A.CONTRASTS["primary"], lambda x: x["miou"], keys=keys)
    assert abs(est["mean"] - mean) <= 1e-12
    h = done["results"][("covered_30", "per quarter", 120)][("pixels", "halves")]
    assert {f: h["more"]["selected"][f] + h["other"]["selected"][f]
            for f in D.FOLDS} == D.COVERED_30_FOLDS
    assert h["difference"]["by_half"] == {k: h[k]["quarters"] for k in ("more", "other")}
    places = {p.cube: sum(v["covered_30"] for (c, _, _), v in done["info"].items()
                          if c == p.cube) for p in D.PLACES}
    assert places == D.COVERED_30_PLACES


def test_every_epoch_and_set_is_estimated(done):
    assert set(done["results"]) == {(s, m, e) for s in A.SETS for m in ("per quarter", "pooled")
                                    for e in D.EVALUATION_EPOCHS}


# the expectations

def test_the_expectations_follow_the_judging_rule(done):
    ex = {e["id"]: e for e in done["expectations"]}
    est = done["results"][("all", "per quarter", 120)]
    p = ex["EX1"]["parts"][0]
    assert p["value"] == est[("pixels", "miou")]["mean"] and p["holds"] == (p["value"] > 0)
    assert ex["EX4"]["parts"][0]["inequality"] == "< 0"
    assert ex["EX4"]["parts"][0]["holds"] == (est[("colors by pixel size", "miou")]["mean"] < 0)
    for e in ex.values():
        holds = [q["holds"] for q in e["parts"]]
        want = "not met" if False in holds else "met" if all(holds) else "not assessable"
        assert e["status"] == want
    g = A.group_difference(est, "colors at 3 m")
    head = (sum(est[("colors at 3 m", f"iou:{k}")]["mean"] for k in A.GROUP_A) / 3
            - sum(est[("colors at 3 m", f"iou:{k}")]["mean"] for k in A.GROUP_B) / 2)
    assert abs(g["mean"] - head) <= 1e-12


def fake(values):
    return A.summary(dict(zip(D.FOLDS, values)))


def test_a_part_is_assessable_only_with_every_fold():
    p = A.part("x", fake([0.1, None, 0.2, 0.3]))
    assert p["holds"] is None and p["value"] is None and p["folds_holding"] == 3
    p = A.part("x", fake([0.1, -0.5, 0.2, 0.0]))
    assert p["holds"] is False and p["fold_signs"] == {"NW": 1, "NE": -1, "SW": 1, "SE": 0}
    assert A.part("x", fake([-0.1, -0.2, -0.1, 0.05]), sign=-1)["holds"] is True


# refusals

def edit(world, name, change):
    p = world / "runs" / name
    rec = json.loads(p.read_text())
    change(rec)
    p.write_bytes(S.json_bytes(rec))


def first(rec, arm="F3", ep="120"):
    return rec["evaluations"][ep][arm][0]


@pytest.mark.parametrize("broken, check", [
    ("a smoke record", "R12"), ("two GPU models", "R12"), ("eleven runs", "R12"),
    ("a capped run", "R12"), ("a repeated record", "R14"), ("another plan", "R14"),
    ("another build", "R14"), ("another manifest", "R14"), ("fewer recounts", "R14"),
    ("another training code", "R14"), ("a transposed matrix", "R13"),
    ("permuted classes", "R13"), ("an IoU that doesn't recompute", "R13"),
    ("a share that doesn't recompute", "R13"), ("the wrong quarter", "R13"),
    ("a missing quarter", "R13"), ("boundary and interior that don't sum", "R13"),
    ("a fractional count", "R13")])
def test_the_analysis_refuses(world, broken, check):
    n = "NW_s0.json"

    def transpose(r):
        x = first(r)
        x["confusion"] = np.array(x["confusion"]).T.tolist()

    def permute(r):
        x = first(r)
        for k in ("confusion", "confusion_boundary", "confusion_interior"):
            m = np.array(x[k])[[1, 0, 2, 3, 4]][:, [1, 0, 2, 3, 4]]
            x[k] = m.tolist()

    def unsum(r):
        x = first(r)
        b = np.array(x["confusion_boundary"])
        b[0, 1] += 1
        b[0, 2] -= 1
        x["confusion_boundary"] = b.tolist()

    changes = {
        "a smoke record": lambda r: r.update(smoke=True),
        "two GPU models": lambda r: r.update(gpu="NVIDIA H100 80GB HBM3"),
        "a capped run": lambda r: r["settings"].update(max_batches=4),
        "another plan": lambda r: r.update(plan_sha256={"plan.json": "0" * 64}),
        "another build": lambda r: r["build"].update(build_audit_sha256="0" * 64),
        "another manifest": lambda r: r.update(store_manifest_sha256="0" * 64),
        "fewer recounts": lambda r: r.update(recounted_matrices=6911),
        "another training code": lambda r: r["code"]["files"].update(
            {next(iter(r["code"]["files"])): "0" * 64}),
        "a transposed matrix": transpose, "permuted classes": permute,
        "an IoU that doesn't recompute": lambda r: first(r)["iou"].update(water=0.5),
        "a share that doesn't recompute": lambda r: first(r).update(share_interior=0.1),
        "the wrong quarter": lambda r: first(r).update(quarter="SE"),
        "a missing quarter": lambda r: r["evaluations"]["40"]["F10"].pop(3),
        "boundary and interior that don't sum": unsum,
        "a fractional count": lambda r: first(r)["confusion_interior"][0].__setitem__(0, 1.5),
    }
    if broken == "eleven runs":
        (world / "runs" / n).unlink()
    elif broken == "a repeated record":
        shutil.copy(world / "runs" / "NE_s1.json", world / "runs" / "NE_s2.json")
    else:
        edit(world, n, changes[broken])
    with pytest.raises(CheckFailed, match=check):
        analyse(world)
    assert not (world / "out" / "audit.json").exists()


@pytest.mark.parametrize("broken", ["a build record changed", "windows.csv", "a build check",
                                    "the build's plan"])
def test_the_analysis_refuses_another_build_or_code(world, broken):
    runs = world / "runs"
    if broken == "a build record changed":
        p = runs / "offsets.csv"
        p.write_text(p.read_text() + "\n")
    elif broken == "windows.csv":
        p = world / "refs" / "windows.csv"
        p.write_text(p.read_text() + "\n")
    else:
        audit = json.loads((runs / "build_audit.json").read_text())
        if broken == "a build check":
            audit["checks"].pop("R9")
        else:
            audit["plan_sha256"] = {"plan.json": "1" * 64}
        (runs / "build_audit.json").write_bytes(S.json_bytes(audit))
    with pytest.raises(CheckFailed, match="R14"):
        analyse(world)


def test_existing_outputs_are_not_overwritten(world):
    (world / "out").mkdir()
    (world / "out" / "analysis.txt").write_text("x")
    with pytest.raises(CheckFailed, match="outputs"):
        analyse(world)


def test_a_counted_analysis_needs_git_and_the_plan(world, monkeypatch):
    with pytest.raises(CheckFailed, match="R14.*git"):
        analyse(world, require_plan=True, git=None)
    clean = lambda: {"commit": "d" * 40, "clean": True}  # noqa: E731
    monkeypatch.setattr(B, "plan_state", lambda design=D: dict(B.ABSENT))
    with pytest.raises(CheckFailed, match="R14.*absent"):
        analyse(world, require_plan=True, git=clean, tracked=lambda p: [])


@pytest.mark.skipif(not COUNTED, reason="the plan is private")
def test_a_counted_analysis_passes_with_git_and_the_plan(world):
    res = analyse(world)
    assert res["audit"]["reproduction"] is False
    shutil.rmtree(world / "out")
    with pytest.raises(CheckFailed, match="commit"):
        analyse(world, tracked=lambda p: ["NW_s0.json"])


# more negative tests

def tiny(boundary_empty_in, interior_empty_in=()):
    """One quarter a fold, every arm and seed perfect: each class 1,024 pixels; the boundary or
    the interior empty in the folds named."""
    c, info, keys = {}, {}, []
    for f in D.FOLDS:
        key = (f, "x", "2018-01-01")
        keys.append(key)
        q = np.eye(5, dtype=np.int64) * 1024
        b = np.zeros_like(q) if f in boundary_empty_in else q // 2
        b = q.copy() if f in interior_empty_in else b
        info[("x", "2018-01-01", f)] = {"half": "more", "boundary": b.sum(1).tolist(),
                                        "interior": (q - b).sum(1).tolist()}
        for s in D.SEEDS:
            for a in D.ARMS:
                iou, miou = A.iou_from(q)
                c[(f, s, "x", "2018-01-01", f, a, 120)] = {
                    "q": q, "b": b, "i": q - b, "miou": miou,
                    "iou": dict(zip(CLASSES, iou.tolist())), "sb": A.share_of(b),
                    "si": A.share_of(q - b)}
    return c, info, keys


def test_the_pooled_sensitivity_reports_every_measure_and_arm():
    """Each arm's mIoU, each region's own share, and the regional gain kept, undefined,
    where the boundary is empty in every fold; the interior empty in one fold."""
    c, info, keys = tiny(boundary_empty_in=D.FOLDS)
    out = A.pooled_set(c, info, keys, 120)
    for name in A.CONTRASTS:
        assert {m for (n, m) in out if n == name} == set(A.POOLED) | {"halves:difference"}
    for name in A.LEVELS:
        assert {m for (n, m) in out if n == name} == {"miou"}
        assert out[(name, "miou")]["mean"] == 1.0
    reg = out[("primary", "regional")]
    assert reg["assessable"] is False and set(reg["folds"].values()) == {None}
    assert out[("primary", "share_boundary")]["assessable"] is False
    assert out[("primary", "share_interior")]["mean"] == 0.0
    assert out[("primary", "miou")]["support"]["NW"]["boundary_pixels"] == 0
    c, info, keys = tiny(boundary_empty_in=(), interior_empty_in=("SE",))
    out = A.pooled_set(c, info, keys, 120)
    assert out[("primary", "share_interior")]["folds"]["SE"] is None
    assert out[("primary", "share_boundary")]["mean"] == 0.0


def test_the_exported_rows_carry_their_counts_and_the_threshold(done):
    """The halves' quarters by half, the pooled supports, and the threshold of
    practical interest beside each contrast's values, in fold_level.csv as written."""
    import csv
    rows = list(csv.DictReader(open(done["tmp"] / "out" / "fold_level.csv")))
    half = next(r for r in rows if (r["set"], r["method"], r["epoch"], r["contrast"],
                                    r["measure"]) == ("covered_30", "per quarter", "120",
                                                      "pixels", "halves:difference"))
    h = done["results"][("covered_30", "per quarter", 120)][("pixels", "halves")]
    assert [int(half[f"n_more_{f}"]) for f in D.FOLDS] == \
        [h["more"]["quarters"][f] for f in D.FOLDS]
    pooled = next(r for r in rows if (r["method"], r["contrast"], r["measure"]) ==
                  ("pooled", "primary", "regional"))
    assert json.loads(pooled["support"])["NW"]["quarters"] == 96
    assert pooled["threshold"] == "0.02" and pooled["practical"] in ("True", "False")
    level = next(r for r in rows if r["contrast"] == "arm F3")
    assert level["threshold"] == "" and level["practical"] == ""


def test_the_identities_cover_the_halves_and_the_pooled_values(done):
    """A half's or a pooled contrast's value off by more than 1e-12 stops R13."""
    import copy
    est = copy.deepcopy(done["results"][("all", "per quarter", 120)])
    est[("primary", "halves")]["more"]["folds"]["NW"] += 1e-9
    with pytest.raises(CheckFailed, match="R13.*halves:more"):
        A.check_identities(est)
    est = copy.deepcopy(done["results"][("all", "pooled", 120)])
    assert A.check_identities(est) <= 1e-12
    est[("primary", "share_interior")]["mean"] += 1e-9
    with pytest.raises(CheckFailed, match="R13.*share_interior"):
        A.check_identities(est)


def test_an_absent_class_predicted_once_is_undefined():
    """The near-infrared post's rule, support > 0."""
    cm = np.eye(5, dtype=np.int64) * 1024
    cm[4, 4] = 0
    cm[0, 0] -= 1
    cm[0, 4] = 1
    iou, miou = A.iou_from(cm)
    assert np.isnan(iou[4]) and miou is None


def test_a_quarter_below_the_floor_and_a_wrong_place_mix_are_refused(done, world):
    """A class under 1,024 pixels; the covered quarters moved between places
    within a fold, keeping the fold's count; a repeated 30-day row."""
    runs = world / "runs"
    records = {n: (runs / n).read_bytes() for n in A.BUILD_RECORDS}
    windows = (world / "refs" / "windows.csv").read_bytes()
    assert A.quarter_info(records, windows)
    rows = A.rows_of(records["boundary.csv"])
    rows[0]["interior_water"] = "0"
    rows[0]["boundary_water"] = "1000"
    bnd = sum(int(rows[0][f"boundary_{c}"]) for c in CLASSES)
    inr = sum(int(rows[0][f"interior_{c}"]) for c in CLASSES)
    rows[0]["share"] = f"{bnd}/{bnd + inr}"
    with pytest.raises(CheckFailed, match="R13.*fewer than 1024"):
        A.quarter_info({**records, "boundary.csv": S.csv_bytes(list(rows[0]), rows)}, windows)
    w = A.rows_of(windows)
    places = [p.cube for p in D.PLACES]
    covered = next(r for r in w if r["cube"] == places[0] and r["quarter"] == "NW"
                   and r["n_clear_strict"] == r["n_pixels"])
    uncovered = next(r for r in w if r["cube"] == places[1] and r["quarter"] == "NW"
                     and r["n_clear_strict"] != r["n_pixels"])
    covered["n_clear_strict"], uncovered["n_clear_strict"] = \
        uncovered["n_clear_strict"], covered["n_clear_strict"]
    with pytest.raises(CheckFailed, match="R7.*by place"):
        A.quarter_info(records, S.csv_bytes(list(w[0]), w))
    w = A.rows_of(windows)
    with pytest.raises(CheckFailed, match="R13.*repeated"):
        A.quarter_info(records, S.csv_bytes(list(w[0]), w + w[:1]))


@pytest.mark.parametrize("v, want", [(0, "0"), (0.0, "0"), (1e-8, "+0.00000001"),
                                     (-3e-7, "-0.0000003"), (0.019999, "+0.019999"),
                                     (-0.0200004, "-0.0200004"), (0.02, "+0.020"),
                                     (0.1234, "+0.123"), (None, "n/a")])
def test_the_formatter_keeps_every_judgment(v, want):
    """Zero as 0, a nonzero value never shown as zero, and the threshold never crossed
    or touched by rounding."""
    assert A.fmt(v) == want


@pytest.mark.parametrize("broken", ["difference", "supports"])
def test_r14_the_normalization_check_each_run_recorded(world, broken):
    """A run's recorded difference above 1e-12, or a fold's supports differing between
    seeds."""
    if broken == "difference":
        edit(world, "SW_s1.json", lambda r: r["normalization"]["check"].update(
            largest_relative_difference=2e-12))
    else:
        edit(world, "SW_s1.json", lambda r: r["normalization"]["averaged"].update(
            support=[1] * 15))
    with pytest.raises(CheckFailed, match="R14.*normalization"):
        analyse(world)


@pytest.mark.skipif(not COUNTED, reason="needs the private plan, to be refused")
def test_a_reproduction_is_refused_where_the_plan_is_present(world):
    with pytest.raises(CheckFailed, match="R14.*copy has it"):
        analyse(world, require_plan=False, git=None)


def test_a_reproduction_labels_what_r14_checked(tmp_path, monkeypatch):
    """In a copy without the plan, R14's private part is reported as not applicable."""
    monkeypatch.setattr(B, "plan_state", lambda design=D: dict(B.ABSENT))
    make_world(tmp_path, reproduction=True)
    res = analyse(tmp_path, git=None, require_plan=False, tracked=None)
    r14 = res["audit"]["checks"]["R14"]
    assert r14.startswith("reproduction") and "not applicable" in r14
