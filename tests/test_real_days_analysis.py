"""The real-days post's analysis: its estimands against a separate computation with pandas from
its own cell table, and R10 to R12 failing on broken run files, with nothing written."""
from __future__ import annotations

import dataclasses
import datetime as dt
import importlib
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import real_days_fixtures as F

D, B = F.modules()
A = importlib.import_module("real_days_analysis")

CLASSES = list(D.DESIGN.classes)
LABEL_DATES = (dt.date(2018, 4, 1), dt.date(2018, 5, 1), dt.date(2018, 6, 1))


GIT = {"commit": "d" * 40, "clean": True}


def refs_of(runs):
    """The reference tables the world's build read, beside its runs folder."""
    folder = Path(runs).parent / "refs"
    return {"windows": folder / "windows.csv", "block_coverage": folder / "block_coverage.csv",
            "label_cells": folder / "label_cells.csv", "screen_result": D.SCREEN}


def write_refs(runs, quarters):
    """The gap-filling post's three tables, agreeing with the world's quarters."""
    paths = refs_of(runs)
    paths["windows"].parent.mkdir(parents=True, exist_ok=True)
    win, blk, lab = [], [], []
    for (cube, date, q), x in sorted(quarters.items()):
        base = {"cube": cube, "date": date, "quarter": q}
        for (a, b), n in zip(D.BLOCKS, x["covered"]):
            win.append({**base, "window": f"block_{a}_{b}", "complete": "true",
                        "n_pixels": 262144, "n_covered": n})
        n3 = 262144 if x["covered_all"] else 10
        blk.append({**base, "n_pixels": 262144, "n_blocks_0": 0, "n_blocks_1": 0,
                    "n_blocks_2": 262144 - n3, "n_blocks_3": n3})
        lab.append({**base, "l1_all_1": "true" if x["status"] == "fully_actual" else "false",
                    "l1_all_100": "true" if x["status"] == "entirely_filled" else "false"})
    for name, rows in (("windows", win), ("block_coverage", blk), ("label_cells", lab)):
        with open(paths[name], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    return paths


def small_design():
    d = dataclasses.replace(D.DESIGN, places=D.DESIGN.places[:2], label_dates=LABEL_DATES)
    return dataclasses.replace(d, n_frames=6, n_quarters=24, n_covered_all=0, statuses=())


def write_world(folder, seed=0, skill=(0.50, 0.55, 0.60, 0.62)):
    """A build's audit and twelve run files whose matrices favour the later arms."""
    rng = np.random.default_rng(seed)
    d = small_design()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "composites.sha256").write_text("x  frame.npz\n")
    (folder / "inputs.sha256").write_text("y  file.tif\n")
    frames, quarters = [], {}
    statuses = ("fully_actual", "entirely_filled", "other")
    for p in d.places:
        for day in d.label_dates:
            qs = []
            for i, q in enumerate(D.FOLDS):
                st = statuses[(i + day.month) % 3]
                cov = bool((i + day.month) % 2)
                qs.append({"quarter": q, "status": st, "covered_all": cov,
                           "covered": [100, 90, 80],
                           "support": [int(x) for x in rng.integers(2000, 9000, 5)]})
                quarters[(p.cube, day.isoformat(), q)] = qs[-1]
            frames.append({"cube": p.cube, "date": day.isoformat(), "quarters": qs})
    counts = {s: sum(q["status"] == s for q in quarters.values()) for s in statuses}
    d = dataclasses.replace(d, n_covered_all=sum(q["covered_all"] for q in quarters.values()),
                            statuses=tuple((s, counts[s]) for s in statuses))
    audit = {"composites_sha256": B.sha256(folder / "composites.sha256"),
             "inputs_sha256": B.sha256(folder / "inputs.sha256"),
             "checks": {f"R{i}": "passed" for i in range(1, 8)}, "frames": frames,
             "plan": B.plan_state(),
             "references": {k: B.sha256(p) for k, p in write_refs(folder, quarters).items()},
             "code": {"commit": "a" * 40, "clean": True, "files": B.code_hashes(B.CODE_FILES)}}
    (folder / "composite_audit.json").write_text(json.dumps(audit))
    build = {"composite_audit_sha256": B.sha256(folder / "composite_audit.json"),
             "commit": "a" * 40, "files": audit["code"]["files"],
             "composites_sha256": audit["composites_sha256"],
             "inputs_sha256": audit["inputs_sha256"]}
    keys = [(p.cube, day.isoformat()) for p in d.places for day in d.label_dates]
    for fold in D.FOLDS:
        for seed_ in D.SEEDS:
            ev = {}
            for ep in D.EVAL_EPOCHS:
                ev[str(ep)] = {}
                for arm, p_right in zip(A.ARMS, skill):
                    rows = []
                    for cube, date in keys:
                        sup = quarters[(cube, date, fold)]["support"]
                        cm = np.zeros((5, 5), np.int64)
                        for i, n in enumerate(sup):
                            right = rng.binomial(n, min(0.95, p_right + ep / 2000))
                            cm[i, i] = right
                            others = [j for j in range(5) if j != i]
                            cm[i, others] = rng.multinomial(n - right, [0.25] * 4)
                        iou, miou = A.iou_from(cm)
                        rows.append({"cube": cube, "date": date, "quarter": fold,
                                     "labelled": int(cm.sum()), "confusion": cm.tolist(),
                                     "iou": dict(zip(CLASSES, iou.tolist())), "miou": miou})
                    ev[str(ep)][arm] = rows
            rec = {"fold": fold, "seed": seed_, "smoke": False, "settings": A.TRAIN_SETTINGS,
                   "frames": [list(k) for k in keys], "checks": {"R8": "passed", "R9": "passed",
                                                                 "R10": "passed"},
                   "history": [{"epoch": e, "batches": D.BATCHES_PER_EPOCH}
                               for e in range(1, D.EPOCHS + 1)],
                   "steps": D.EPOCHS * D.BATCHES_PER_EPOCH, "evaluations": ev,
                   "store_manifest_sha256": audit["composites_sha256"],
                   "inputs_sha256": audit["inputs_sha256"], "gpu": "NVIDIA H100 80GB HBM3",
                   "plan": {"plan": D.PLAN_SHA256, "amendments": D.AMENDMENTS_SHA256},
                   "classes": list(CLASSES), "arms": dict(D.ARMS),
                   "start_sha256": f"{seed_:064d}", "build": build,
                   "weights": {a: {"file": f"{fold}_s{seed_}_{a}_ep120.pt", "sha256": "e" * 64}
                               for a in A.ARMS},
                   "code": {"commit": "b" * 40, "clean": True, "launcher": "c" * 64,
                            "files": B.code_hashes(A.TRAINING_FILES)}}
            (folder / f"{fold}_s{seed_}.json").write_text(json.dumps(rec))
    return d


PUBLISHED_WITHOUT = D.PLAN  # the plan's path; the public tree has its SHA-256, not the file


@pytest.fixture(autouse=True)
def the_frozen_plan(monkeypatch):
    """Where the plan's files aren't present, as in the public tree, a counted analysis reads
    the frozen plan's SHA-256 in their place; a test that moves the plan's path still finds it
    absent. Where they are present, the files themselves are read and checked."""
    if not PUBLISHED_WITHOUT.exists():
        read = B.plan_state
        monkeypatch.setattr(B, "plan_state", lambda: {
            "plan": D.PLAN_SHA256, "amendments": D.AMENDMENTS_SHA256}
            if D.PLAN == PUBLISHED_WITHOUT else read())


@pytest.fixture
def world(tmp_path):
    runs = tmp_path / "runs"
    return write_world(runs), runs


def analyse(design, runs, out=None, require_plan=False, **kw):
    git = (lambda: dict(GIT)) if require_plan else None
    return A.analyse(design, runs, out or runs, refs=refs_of(runs), git=git,
                     require_plan=require_plan, tracked=lambda paths: [],
                     log=lambda *a: None, **kw)


def edit_run(runs, name, change):
    p = runs / name
    rec = json.loads(p.read_text())
    change(rec)
    p.write_text(json.dumps(rec))


def test_the_estimands_match_pandas_on_the_cell_table(world):
    design, runs = world
    out = analyse(design, runs)
    df = pd.read_csv(runs / "cell_level.csv")
    assert len(df) == 12 * 6 * 4 * 4
    exs = {e["id"]: e for e in out["expectations"]}
    s = out["results"].summaries

    def contrast(a, b, col, ep=120, sub=None):
        x = df[df.epoch == ep] if sub is None else df[(df.epoch == ep) & sub(df)]
        w = x.pivot_table(index=["fold", "seed", "cube", "date"], columns="arm", values=col)
        q = (w[a] - w[b]).groupby(level=["fold", "cube", "date"]).mean()
        return q.groupby(level="fold").mean()

    for a, b in A.CONTRASTS:
        f = contrast(a, b, "miou")
        got = s[("all", 120, A.name(a, b), "miou")]
        assert abs(f.mean() - got["mean"]) < 1e-12 and abs(f.std(ddof=1) - got["sd"]) < 1e-12
        assert int((f > 0).sum()) == got["n_positive"]
    v = contrast("h90", "baseline", "miou")
    assert exs["EX2"]["values"]["h90 - baseline"] == pytest.approx(v.mean(), abs=1e-12)
    assert exs["EX2"]["met"] == (v.mean() >= 0.020)
    assert exs["EX2"]["folds_holding"] == int((v >= 0.020).sum())
    inc = [contrast(a, b, "miou").mean() for a, b in A.INCREMENTS]
    assert exs["EX3"]["met"] == (inc[0] > inc[1] > inc[2])
    for c in ("agriculture", "forest_veg"):
        assert exs["EX4"]["values"][f"iou:{c}"] == pytest.approx(
            contrast("h90", "baseline", f"iou_{c}").mean(), abs=1e-12)
    cov = contrast("h90", "baseline", "miou", sub=lambda x: x.covered_all)
    assert s[("covered_all", 120, "h90 - baseline", "miou")]["mean"] == pytest.approx(
        cov.mean(), abs=1e-12)
    r = contrast("h90", "baseline", "rate_agriculture_to_forest_veg", ep=40)
    assert s[("all", 40, "h90 - baseline", "rate:agriculture_to_forest_veg")]["mean"] == \
        pytest.approx(r.mean(), abs=1e-12)
    assert out["results"].increments_check < 1e-12
    for n in A.OUTPUTS:
        assert (runs / n).exists()


def test_the_pooled_sensitivity_and_the_status_comparison(world):
    design, runs = world
    res = analyse(design, runs)["results"]
    df = pd.read_csv(runs / "cell_level.csv")
    x = df[df.epoch == 120]
    for f in D.FOLDS:
        per_seed = []
        for s in D.SEEDS:
            m = {arm: sum(np.array(json.loads(c)) for c in
                          x[(x.fold == f) & (x.seed == s) & (x.arm == arm)].confusion)
                 for arm in ("h90", "baseline")}
            per_seed.append(A.iou_from(m["h90"])[1] - A.iou_from(m["baseline"])[1])
        assert res.pooled[(120, "h90 - baseline")][f]["miou"] == pytest.approx(
            np.mean(per_seed), abs=1e-12)
    w = x.pivot_table(index=["fold", "seed", "cube", "date", "status"], columns="arm",
                      values="miou")
    q = (w["h90"] - w["baseline"]).groupby(level=["fold", "cube", "date", "status"]).mean()
    for st, n in design.statuses:
        got = res.status[("h90 - baseline", "miou", st)]
        sel = q[q.index.get_level_values("status") == st]
        assert got["n"] == n == len(sel) and got["value"] == pytest.approx(sel.mean(), abs=1e-12)


def test_the_expectations_file_records_every_value_unrounded(world):
    design, runs = world
    analyse(design, runs)
    ex = json.loads((runs / "expectations.json").read_text())["expectations"]
    assert [e["id"] for e in ex] == ["EX1", "EX2", "EX3", "EX4"]
    assert all(isinstance(v, float) for e in ex for v in e["values"].values())
    assert [e["statement"] for e in ex] == [s for _, s in D.EXPECTATIONS]


def bad(world, check, change=None, name="NW_s0.json", design=None):
    d, runs = world
    if change:
        if name is None:
            change(runs)
        else:
            edit_run(runs, name, change)
    with pytest.raises(B.CheckFailed) as e:
        analyse(design or d, runs)
    assert e.value.check == check
    assert not any((runs / n).exists() for n in A.OUTPUTS)


TRAIN_PY = "posts/2026-12-real-days/scripts/real_days_train.py"


def set_key(path, value):
    def change(rec):
        node = rec
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
    return change


@pytest.mark.parametrize("label,check,change,name", [
    ("missing run", "R11", lambda runs: (runs / "SE_s2.json").unlink(), None),
    ("extra run", "R11", lambda runs: (runs / "SE_s3.json").write_text("{}"), None),
    ("smoke", "R10", set_key(["smoke"], True), "NW_s0.json"),
    ("capped", "R10", set_key(["settings", "max_batches"], 4), "NW_s0.json"),
    ("119 epochs", "R10", lambda r: r["history"].pop(), "NE_s1.json"),
    ("other GPU", "R10", set_key(["gpu"], "NVIDIA A100 80GB PCIe"), "SW_s2.json"),
    ("other code", "R10", set_key(["code", "files", TRAIN_PY], "1" * 64), "SW_s2.json"),
    ("other store", "R10", set_key(["store_manifest_sha256"], "0" * 64), "NW_s1.json"),
    ("a failed check", "R10", set_key(["checks", "R9"], "failed"), "NW_s1.json"),
])
def test_r10_r11_on_the_runs(world, label, check, change, name):
    bad(world, check, change, name)


def mutate_row(fn):
    def change(rec):
        fn(rec["evaluations"]["120"]["h60"])
    return change


def bump_cm(rows):
    rows[0]["confusion"][0][1] += 1


def wrong_miou(rows):
    rows[1]["miou"] += 1e-9


def repeat_row(rows):
    rows.append(dict(rows[0]))


def drop_row(rows):
    rows.pop()


@pytest.mark.parametrize("fn", [bump_cm, wrong_miou, repeat_row, drop_row])
def test_r11_on_the_rows(world, fn):
    bad(world, "R11", mutate_row(fn), "SE_s0.json")


def test_r12_the_builds_audit_and_manifests_agree(world):
    _, runs = world
    (runs / "inputs.sha256").write_text("changed\n")
    bad(world, "R12")


def test_existing_outputs_are_kept(world):
    d, runs = world
    (runs / "analysis.txt").write_text("earlier")
    with pytest.raises(B.CheckFailed, match="outputs"):
        analyse(d, runs)
    assert (runs / "analysis.txt").read_text() == "earlier"


def test_a_reproduction_without_the_plan_is_recorded(world, monkeypatch, tmp_path):
    d, runs = world
    monkeypatch.setattr(D, "PLAN", tmp_path / "absent.json")
    with pytest.raises(B.CheckFailed, match="plan"):
        A.analyse(d, runs, runs, refs=refs_of(runs), git=lambda: dict(GIT),
                  tracked=lambda paths: [], log=lambda *a: None)
    out = A.analyse(d, runs, runs, refs=refs_of(runs), git=None, require_plan=False,
                    log=lambda *a: None)
    assert out["audit"]["plan"] == {"plan": "absent", "amendments": "absent"}


# after review P3-E1

def edit_audit(runs, change, rebind=True):
    """Change the build's audit; with rebind, every run records the changed build, so the check
    the change aims at is the one that stops the analysis."""
    p = runs / "composite_audit.json"
    audit = json.loads(p.read_text())
    change(audit)
    p.write_text(json.dumps(audit))
    if rebind:
        code = audit.get("code") or {}
        for q in runs.glob("*_s*.json"):
            edit_run(runs, q.name, lambda r: r.update(build={
                **r["build"], "composite_audit_sha256": B.sha256(p),
                "commit": code.get("commit"), "files": code.get("files")}))


@pytest.mark.parametrize("label,check,change", [
    ("checks named", "R12", lambda a: a.update(checks={"R1": "passed"})),
    ("a frame twice", "R11", lambda a: a["frames"].append(a["frames"][0])),
    ("another key", "R11", lambda a: a["frames"][0]["quarters"][0].update(quarter="XX")),
    ("a status moved", "R11", lambda a: a["frames"][0]["quarters"][0].update(
        status=next(s for s in ("fully_actual", "entirely_filled", "other")
                    if s != a["frames"][0]["quarters"][0]["status"]))),
    ("support below the floor", "R11", lambda a: a["frames"][0]["quarters"][0].update(
        support=[10, 10, 10, 10, 10])),
    ("other code", "R12", lambda a: a["code"]["files"].update(
        {"posts/2026-12-real-days/scripts/real_days_design.py": "1" * 64})),
    ("other references", "R12", lambda a: a["references"].update(screen_result="2" * 64)),
])
def test_the_builds_audit_is_checked(world, label, check, change):
    _, runs = world
    edit_audit(runs, change)
    bad(world, check)


def raw_edit(runs, name, old, new):
    p = runs / name
    p.write_text(p.read_text().replace(old, new, 1))


def fractional(rows):
    rows[0]["confusion"][0][0] += 0.5


def negative(rows):
    row = rows[0]["confusion"][0]
    row[0], row[1] = row[0] + row[1] + 1, -1


@pytest.mark.parametrize("label,check,change", [
    ("a fractional count", "R11", fractional),
    ("a negative count", "R11", negative),
    ("labelled", "R11", lambda rows: rows[0].update(labelled=rows[0]["labelled"] + 1)),
    ("IoU keys", "R11", lambda rows: rows[0].update(iou=dict(reversed(rows[0]["iou"].items())))),
])
def test_r11_the_matrices_and_scores_as_recorded(world, label, check, change):
    bad(world, check, mutate_row(change), "SE_s1.json")


def test_r11_nan_in_a_run_record(world):
    _, runs = world
    p = runs / "NE_s2.json"
    rec = json.loads(p.read_text())
    rec["evaluations"]["120"]["h90"][0]["miou"] = float("nan")
    p.write_text(json.dumps(rec))
    bad(world, "R11")


@pytest.mark.parametrize("label,change,name", [
    ("classes", set_key(["classes"], ["wrong"]), "NW_s0.json"),
    ("arms", set_key(["arms", "h30"], 8), "NW_s0.json"),
    ("start", set_key(["start_sha256"], "9" * 64), "SE_s1.json"),
    ("launcher", set_key(["code", "launcher"], "d" * 64), "SW_s0.json"),
])
def test_r10_what_each_run_records(world, label, change, name):
    bad(world, "R10", change, name)


def test_r10_code_absent_from_every_run(world):
    _, runs = world
    for p in runs.glob("*_s*.json"):
        edit_run(runs, p.name, lambda r: r.update(code={}))
    bad(world, "R10")


def counted(world):
    d, runs = world
    with pytest.raises(B.CheckFailed) as e:
        analyse(d, runs, require_plan=True)
    return e.value.check


def test_a_counted_analysis_needs_commits_and_weights(world):
    d, runs = world
    assert analyse(d, runs, require_plan=True)["audit"]["commits"] == {
        "build": "a" * 40, "training": "b" * 40, "analysis": "d" * 40}


@pytest.mark.parametrize("change,name", [
    (set_key(["code", "commit"], "c" * 40), "NE_s0.json"),
    (set_key(["code", "clean"], False), "NE_s0.json"),
    (lambda r: [x.update(code={**x["code"], "launcher": None}) for x in [r]], "NE_s0.json"),
    (lambda r: r["weights"].pop("h60"), "SW_s1.json"),
    (set_key(["plan", "plan"], "0" * 64), "SE_s2.json"),
])
def test_r10_r12_a_counted_analysis_refuses(world, change, name):
    edit_run(world[1], name, change)
    assert counted(world) == "R10"


def test_r12_the_build_under_another_plan(world):
    edit_audit(world[1], lambda a: a.update(plan={"plan": "absent", "amendments": "absent"}))
    assert counted(world) == "R12"


def test_status_and_pooled_values_are_written_and_the_threshold_marked(world):
    d, runs = world
    analyse(d, runs)
    rows = list(csv.DictReader(open(runs / "fold_level.csv")))
    status = [r for r in rows if r["aggregation"].startswith("status:")]
    assert {r["measure"] for r in status} == {"miou"} | {f"iou:{c}" for c in d.classes}
    assert all(r["fold"] == "pooled" for r in status)
    text = (runs / "analysis.txt").read_text()
    assert "iou:agriculture" in text.split("pooled confusion")[1]
    ex = json.loads((runs / "expectations.json").read_text())["expectations"]
    for e in ex:
        for v in e["values"].values():
            assert repr(v) in text
    assert "* marks" in text


# after round 2 of review P3-E1

def exchange_flags(a):
    """Two quarters of the first frame exchange status and coverage, every total unchanged."""
    q = a["frames"][0]["quarters"]
    i = next(i for i in range(1, 4) if (q[i]["status"], q[i]["covered_all"]) !=
             (q[0]["status"], q[0]["covered_all"]))
    for k in ("status", "covered_all"):
        q[0][k], q[i][k] = q[i][k], q[0][k]


def test_r11_a_balanced_exchange_of_status_and_coverage(world):
    _, runs = world
    edit_audit(runs, exchange_flags)
    bad(world, "R11")


@pytest.mark.parametrize("label,change", [
    ("unrelated files", lambda a: a.update(code={"files": {"unrelated.py": "0" * 64},
                                                 "commit": "a" * 40, "clean": True})),
    ("a file missing", lambda a: a["code"]["files"].pop("src/geoaiwatch/labels.py")),
])
def test_r12_the_builds_code_record_is_complete(world, label, change):
    _, runs = world
    edit_audit(runs, change)
    bad(world, "R12")


@pytest.mark.parametrize("change", [lambda a: a["code"].pop("commit"),
                                    lambda a: a["code"].update(clean=False)])
def test_r12_a_counted_analysis_needs_the_builds_commit(world, change):
    edit_audit(world[1], change)
    assert counted(world) == "R12"


@pytest.mark.parametrize("label,change", [
    ("absent", lambda r: r.pop("build")),
    ("another audit", lambda r: r["build"].update(composite_audit_sha256="0" * 64)),
    ("another commit", lambda r: r["build"].update(commit="c" * 40)),
    ("other files", lambda r: r["build"].update(files={"unrelated.py": "0" * 64})),
])
def test_r12_every_run_records_this_build(world, label, change):
    bad(world, "R12", change, "SW_s1.json")


def test_r12_an_audit_changed_after_the_runs(world):
    _, runs = world
    edit_audit(runs, lambda a: a.update(seconds={"total": 1.0}), rebind=False)
    bad(world, "R12")


def test_a_counted_analysis_needs_git(world):
    d, runs = world
    with pytest.raises(B.CheckFailed, match="commit"):
        A.analyse(d, runs, runs, refs=refs_of(runs), git=None, require_plan=True,
                  log=lambda *a: None)


def test_the_audit_records_the_build_audits_bytes_as_read(world):
    d, runs = world
    out = analyse(d, runs, require_plan=True)["audit"]
    assert out["composite_audit_sha256"] == B.sha256(runs / "composite_audit.json")
