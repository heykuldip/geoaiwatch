"""The estimands of Post 4 from the twelve runs, with the analysis parts of R12, R13 and R14.

    python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_analysis.py

Each run file is read once. A contrast is a sum of arms' scores with signs, taken within each
test quarter and seed and averaged over the three seeds; the quarters of a fold weigh equally,
a quarter whose score is undefined being left out and listed; the four fold values are reported
with their mean, smallest, largest, standard deviation (divisor n - 1) and signs, and the headline
is their mean. A fold without a defined quarter has no value, and its summary is then not
assessable. Nothing is written unless every check passes.
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import math
import os
import re
import shutil
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pixels_or_colors_build as B  # noqa: E402
import pixels_or_colors_design as D  # noqa: E402

S = B.S
CheckFailed = S.CheckFailed
CODE_FILES = (Path(__file__),) + tuple(B.CODE_FILES)
TRAINING_FILES = (Path(__file__).with_name("pixels_or_colors_train.py"),) + tuple(B.CODE_FILES)
LAUNCHER = D.POST / "slurm" / "pixels_or_colors_runs.sbatch"
OUTPUTS = ("cell_level.csv", "fold_level.csv", "analysis.txt", "expectations.json", "audit.json")
BUILD_RECORDS = ("inputs.sha256", "frames.sha256", "bands.csv", "coverage.csv",
                 "classification_by_class.csv", "boundary.csv", "offsets.csv")
BUILD_CHECKS = {f"R{i}": "pass" for i in range(1, 10)} | {"R14": "build part"}
RUN_CHECKS = {"R10": "passed", "R11": "passed", "R12": "run part", "R13": "run part",
              "R14": "run part"}
ARMS = tuple(D.ARMS)
CLASSES = tuple(D.CLASSES)
K = len(CLASSES)
SHA_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
TOL = 1e-12
QUARTER_PIXELS = 512 * 512
SETTINGS = {"recess": D.RECESS, "crop": D.CROP, "crops_per_frame": D.CROPS_PER_FRAME,
            "batch": D.BATCH, "batches_per_epoch": D.BATCHES_PER_EPOCH, "epochs": D.EPOCHS,
            "eval_epochs": list(D.EVALUATION_EPOCHS), "lr": D.LEARNING_RATE,
            "weight_decay": D.WEIGHT_DECAY, "max_frames": None, "max_batches": None,
            "smoke": False}
# every contrast, as arms with signs, in the plan's order
CONTRASTS = {
    "primary": {"F10+S10": 1, "F3+S4": -1},
    "pixels": {"F3": 1, "F10": -1},
    "pixels with S4": {"F3+S4": 1, "F10+S4": -1},
    "pixels with S10": {"F3+S10": 1, "F10+S10": -1},
    "colors at 3 m": {"F3+S10": 1, "F3+S4": -1},
    "colors at 10 m": {"F10+S10": 1, "F10+S4": -1},
    "colors by pixel size": {"F3+S10": 1, "F3+S4": -1, "F10+S10": -1, "F10+S4": 1},
    "the composite's four at 3 m": {"F3+S4": 1, "F3": -1},
    "the composite's four at 10 m": {"F10+S4": 1, "F10": -1},
    "the four bands by pixel size": {"F10+S4": 1, "F10": -1, "F3+S4": -1, "F3": 1},
}
LEVELS = {f"arm {a}": {a: 1} for a in ARMS}
# the identities: a contrast and the two contrasts whose difference it equals
IDENTITIES = (("primary", "colors at 10 m", "pixels with S4"),
              ("colors by pixel size", "colors at 3 m", "colors at 10 m"),
              ("colors by pixel size", "pixels with S10", "pixels with S4"),
              ("the four bands by pixel size", "the composite's four at 10 m",
               "the composite's four at 3 m"),
              ("the four bands by pixel size", "pixels", "pixels with S4"))
GROUP_A = ("agriculture", "forest_veg", "soil")
GROUP_B = ("impervious", "water")
SETS = ("all", "covered_30")


def layout_keys() -> list:
    return [(p.cube, d.isoformat()) for p in D.PLACES for d in D.MAP_DATES]


# reading the records

def refuse_constant(name):
    raise ValueError(f"{name} isn't a number the runs record")


def load_runs(folder: Path) -> dict:
    """R13: the twelve fold and seed files, each read once, and nothing else."""
    want = {f"{f}_s{s}.json": (f, s) for f in D.FOLDS for s in D.SEEDS}
    found = sorted(p.name for p in Path(folder).glob("*_s*.json"))
    bad = [f"{n} missing" for n in sorted(set(want) - set(found))]
    bad += [f"{n} isn't a run of the plan" for n in sorted(set(found) - set(want))]
    if bad:
        raise CheckFailed("R12", bad)
    runs, seen = {}, {}
    for n, key in want.items():
        raw = (Path(folder) / n).read_bytes()
        try:
            rec = json.loads(raw, parse_constant=refuse_constant)
        except ValueError as e:
            raise CheckFailed("R13", f"{n}: {e}") from e
        sha = S.sha256_bytes(raw)
        if sha in seen:
            raise CheckFailed("R14", f"{n} repeats {seen[sha]}")
        seen[sha] = n
        runs[key] = {"record": rec, "sha256": sha, "name": n}
    return runs


def read_build(runs_dir: Path, plan: dict) -> tuple:
    """R14: the build's audit, read once, naming this plan, every build check passed, and each
    build record the analysis reads with the SHA-256 the audit gives it."""
    raw = (Path(runs_dir) / "build_audit.json").read_bytes()
    audit = json.loads(raw)
    bad = []
    if audit.get("plan_sha256") != plan:
        bad.append(f"the build ran under plan {audit.get('plan_sha256')}, not {plan}")
    if audit.get("checks") != BUILD_CHECKS:
        bad.append(f"the build's checks {audit.get('checks')}")
    records, want = {}, audit.get("records_sha256") or {}
    for n in BUILD_RECORDS:
        b = (Path(runs_dir) / n).read_bytes()
        records[n] = b
        if S.sha256_bytes(b) != want.get(n):
            bad.append(f"{n}: SHA-256 differs from the build's audit")
    names = [line.split("  ", 1)[1] for line in records["frames.sha256"].decode().splitlines()]
    if sorted(names) != sorted(f"frames/{c}_{d}.npz" for c, d in layout_keys()) or \
            len(set(names)) != len(names):
        bad.append("frames.sha256 doesn't list the plan's frames, each once")
    if bad:
        raise CheckFailed("R14", bad)
    return audit, S.sha256_bytes(raw), records


def rows_of(raw: bytes) -> list:
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def quarter_info(records: dict, windows_raw: bytes) -> dict:
    """Per test quarter: its boundary and interior pixels by class, its share and half from
    boundary.csv, its labelled pixels by window from coverage.csv, and whether every pixel is
    covered within 30 days, from the count's windows.csv."""
    info, bad = {}, []
    for r in rows_of(records["boundary.csv"]):
        key = (r["cube"], r["map_date"], r["quarter"])
        bnd = [int(r[f"boundary_{c}"]) for c in CLASSES]
        inr = [int(r[f"interior_{c}"]) for c in CLASSES]
        num, den = (int(x) for x in r["share"].split("/"))
        if key in info or num != sum(bnd) or den != sum(bnd) + sum(inr):
            bad.append(f"{key}: repeated, or a share other than its counts")
        info[key] = {"boundary": bnd, "interior": inr,
                     "labelled": [b + i for b, i in zip(bnd, inr)],
                     "share": Fraction(num, den), "half": r["half"], "rank": int(r["rank"]),
                     "ignored_near": int(r["ignored_near"]), "windows": [0, 0, 0, 0]}
    want = {(c, d, q) for c, d in layout_keys() for q in D.FOLDS}
    if set(info) != want:
        bad.append(f"boundary.csv's keys aren't the 384 test quarters "
                   f"({len(set(info) ^ want)} differ)")
    for r in rows_of(records["coverage.csv"]):
        key = (r["cube"], r["map_date"], r["quarter"])
        if r["class"] != "ignored" and key in info:
            info[key]["windows"] = [a + int(r[k]) for a, k in zip(
                info[key]["windows"], ("window_30", "window_60", "window_90", "window_none"))]
    for r in rows_of(windows_raw):
        key = (r["cube"], r["map_date"], r["quarter"])
        if r["window_days"] == "30" and key in info:
            if "covered_30" in info[key]:
                bad.append(f"{key}: repeated in windows.csv at 30 days")
                continue
            try:
                n, clear = int(r["n_pixels"]), int(r["n_clear_strict"])
            except ValueError:
                bad.append(f"{key}: counts in windows.csv that aren't whole numbers")
                continue
            if n != QUARTER_PIXELS or not 0 <= clear <= n:
                bad.append(f"{key}: {clear} of {n} pixels in windows.csv, not of "
                           f"{QUARTER_PIXELS}")
            info[key]["covered_30"] = clear == n
    for key, q in info.items():
        if min(q["labelled"]) < D.MIN_SUPPORT:
            bad.append(f"{key}: fewer than {D.MIN_SUPPORT} pixels of a retained class")
        if q["windows"] and sum(q["windows"]) != sum(q["labelled"]):
            bad.append(f"{key}: coverage.csv's pixels aren't its labelled pixels")
        if "covered_30" not in q:
            bad.append(f"{key}: not in windows.csv")
    for f in D.FOLDS:
        mine = sorted((v["rank"], v["half"]) for (_, _, q), v in info.items() if q == f)
        if [r for r, _ in mine] != list(range(1, 97)) or \
                [h for _, h in mine] != ["more"] * 48 + ["other"] * 48:
            bad.append(f"fold {f}: the halves aren't ranks 1-48 and 49-96")
    if bad:
        raise CheckFailed("R13", bad)
    n30 = {f: sum(v["covered_30"] for (_, _, q), v in info.items() if q == f) for f in D.FOLDS}
    p30 = {p.cube: sum(v["covered_30"] for (c, _, _), v in info.items() if c == p.cube)
           for p in D.PLACES}
    if n30 != D.COVERED_30_FOLDS or p30 != D.COVERED_30_PLACES or \
            sum(n30.values()) != D.COVERED_ALL[30]:
        raise CheckFailed("R7", f"quarters covered within 30 days by fold {n30} and by place "
                                f"{p30}")
    return info


# R12 and R14 on the runs

def check_runs(runs: dict, plan: dict, build: dict, require_plan: bool) -> dict:
    """R12 and R14 on what each run records about itself, and R10's normalization check as each
    run recorded it."""
    bad, shape = [], []
    gpus, codes, commits, launchers, starts = set(), set(), set(), set(), {}
    supports, ops = {}, set()
    files_want = {S.relative(f, D.REPO) for f in TRAINING_FILES}
    frames = [list(k) for k in layout_keys()]
    for (fold, seed), r in runs.items():
        rec, tag = r["record"], r["name"]
        if (rec.get("fold"), rec.get("seed")) != (fold, seed):
            bad.append(f"{tag}: records fold {rec.get('fold')} and seed {rec.get('seed')}")
        if rec.get("smoke") is not False:
            shape.append(f"{tag}: a smoke run")
        if rec.get("settings") != SETTINGS:
            shape.append(f"{tag}: settings {rec.get('settings')}")
        if rec.get("classes") != list(CLASSES) or rec.get("channels") != list(D.CHANNELS) or \
                rec.get("arms") != {a: list(v) for a, v in D.ARMS.items()}:
            shape.append(f"{tag}: classes, channels or arms aren't the plan's")
        hist = rec.get("history") or []
        if [h.get("epoch") for h in hist] != list(range(1, D.EPOCHS + 1)) or \
                {h.get("batches") for h in hist} != {D.BATCHES_PER_EPOCH} or \
                rec.get("steps") != D.EPOCHS * D.BATCHES_PER_EPOCH:
            shape.append(f"{tag}: not {D.EPOCHS} epochs of {D.BATCHES_PER_EPOCH} batches")
        ev = rec.get("evaluations") or {}
        if sorted(ev) != sorted(str(e) for e in D.EVALUATION_EPOCHS) or \
                any(v is None for v in ev.values()):
            shape.append(f"{tag}: evaluations at {sorted(ev)}")
        if rec.get("frames") != frames or rec.get("n_frames") != len(frames):
            shape.append(f"{tag}: not the plan's frames")
        if rec.get("checks") != RUN_CHECKS:
            bad.append(f"{tag}: checks {rec.get('checks')}")
        if rec.get("recounted_matrices") != 3 * len(ARMS) * 96 * len(D.EVALUATION_EPOCHS):
            bad.append(f"{tag}: {rec.get('recounted_matrices')} matrices recounted")
        if rec.get("plan_sha256") != plan:
            bad.append(f"{tag}: plan {rec.get('plan_sha256')}")
        if rec.get("reproduction") is not (not require_plan):
            bad.append(f"{tag}: reproduction {rec.get('reproduction')}")
        if rec.get("build") != build["identity"]:
            bad.append(f"{tag}: the build it records isn't this one")
        for k, want in (("store_manifest_sha256", "frames.sha256"),
                        ("inputs_sha256", "inputs.sha256"), ("boundary_sha256", "boundary.csv")):
            if rec.get(k) != build["records"][want]:
                bad.append(f"{tag}: {k} isn't the build's")
        fsha = rec.get("frames_sha256")
        if not isinstance(fsha, dict) or fsha != build["frames"]:
            bad.append(f"{tag}: the frames it read aren't the build's manifest")
        c = rec.get("code") or {}
        files = c.get("files")
        if not isinstance(files, dict) or set(files) != files_want or \
                not all(isinstance(v, str) and SHA_RE.fullmatch(v) for v in files.values()):
            bad.append(f"{tag}: the training code's SHA-256 aren't all recorded")
        if require_plan:
            if not COMMIT_RE.fullmatch(str(c.get("commit"))) or c.get("clean") is not True or \
                    not SHA_RE.fullmatch(str(c.get("launcher"))):
                bad.append(f"{tag}: commit {c.get('commit')}, clean {c.get('clean')}, launcher "
                           f"{c.get('launcher')}")
            w = rec.get("weights") or {}
            if set(w) != set(ARMS) or not all(SHA_RE.fullmatch(str(v.get("sha256")))
                                              for v in w.values()):
                bad.append(f"{tag}: the six arms' weights aren't recorded")
        norm = rec.get("normalization") or {}
        chk = norm.get("check") or {}
        if chk.get("tolerance") != TOL or not isinstance(
                chk.get("largest_relative_difference"), float) or \
                not chk["largest_relative_difference"] <= TOL:
            bad.append(f"{tag}: R10's normalization check recorded as {chk}")
        supports.setdefault(fold, set()).add(json.dumps(
            {z: (norm.get(z) or {}).get("support") for z in ("3 m", "averaged")},
            sort_keys=True))
        ops.update(rec.get("nondeterministic_ops") or [])
        starts.setdefault(seed, set()).add(rec.get("start_sha256"))
        gpus.add(rec.get("gpu"))
        codes.add(json.dumps(files, sort_keys=True))
        commits.add(c.get("commit"))
        launchers.add(c.get("launcher"))
    if len(gpus) != 1 or "cpu" in gpus or None in gpus:
        shape.append(f"GPU models {sorted(map(str, gpus))}, not one")
    if shape:
        raise CheckFailed("R12", shape)
    if len(codes) != 1 or len(launchers) != 1 or (require_plan and len(commits) != 1):
        bad.append("the runs ran different code, launchers or commits")
    for seed, st in sorted(starts.items()):
        if len(st) != 1 or None in st:
            bad.append(f"seed {seed}: the four folds' starts differ or aren't recorded")
    for fold, sp in sorted(supports.items()):
        if len(sp) != 1:
            bad.append(f"fold {fold}: the normalization's supports differ between seeds")
    if bad:
        raise CheckFailed("R14", bad)
    return {"gpu": next(iter(gpus)), "code_files": json.loads(next(iter(codes))),
            "commit": next(iter(commits)), "launcher": next(iter(launchers)),
            "nondeterministic_ops": sorted(ops)}


# R13: the cells

def counts_matrix(raw) -> bool:
    return isinstance(raw, list) and len(raw) == K and all(
        isinstance(row, list) and len(row) == K and all(type(v) is int and v >= 0 for v in row)
        for row in raw)


def iou_from(cm: np.ndarray) -> tuple:
    tp = np.diag(cm).astype(float)
    sup, prd = cm.sum(1).astype(float), cm.sum(0).astype(float)
    union = sup + prd - tp
    ok = (sup > 0) & (union > 0)
    iou = np.where(ok, tp / np.where(ok, union, 1), np.nan)
    miou = float(iou.mean()) if ok.all() else None
    return iou, miou


def share_of(cm: np.ndarray):
    total = int(cm.sum())
    return float(np.trace(cm) / total) if total else None


def close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return isinstance(b, (int, float)) and math.isfinite(b) and abs(a - b) <= TOL


def cells(runs: dict, info: dict) -> dict:
    """R13: one record per fold, seed, place, map date, quarter, arm and epoch; whole,
    non-negative matrices of the five classes; the quarter's row sums its labelled pixels by
    class, the boundary and interior matrices' the build's counts, the two summing to the
    quarter's; and the IoU, mIoU and shares recorded recomputing from them."""
    out, bad = {}, []
    for (fold, seed), r in runs.items():
        for ep, by_arm in r["record"]["evaluations"].items():
            if list(by_arm) != list(ARMS):
                bad.append(f"{r['name']} epoch {ep}: arms {list(by_arm)}")
                continue
            for arm, rows in by_arm.items():
                for x in rows:
                    key = (fold, seed, x.get("cube"), x.get("date"), x.get("quarter"), arm,
                           int(ep))
                    if x.get("quarter") != fold:
                        bad.append(f"{key}: a quarter other than the fold's")
                    if key in out:
                        bad.append(f"{key}: repeated")
                    raws = [x.get(k) for k in ("confusion", "confusion_boundary",
                                               "confusion_interior")]
                    if not all(counts_matrix(m) for m in raws):
                        bad.append(f"{key}: a matrix isn't {K} rows of {K} whole counts")
                        continue
                    q, b, i = (np.array(m, np.int64) for m in raws)
                    ref = info.get((x["cube"], x["date"], x["quarter"]))
                    if ref is None:
                        bad.append(f"{key}: not a test quarter")
                        continue
                    if not np.array_equal(b + i, q):
                        bad.append(f"{key}: boundary and interior don't sum to the quarter")
                    if q.sum(1).tolist() != ref["labelled"] or x.get("labelled") != \
                            ref["labelled"] or b.sum(1).tolist() != ref["boundary"] or \
                            i.sum(1).tolist() != ref["interior"]:
                        bad.append(f"{key}: row sums aren't the build's labelled, boundary and "
                                   f"interior pixels")
                    iou, miou = iou_from(q)
                    rec = x.get("iou")
                    sb, si = share_of(b), share_of(i)
                    if not isinstance(rec, dict) or list(rec) != list(CLASSES) or \
                            not close(miou, x.get("miou")) or \
                            not all(close(None if np.isnan(v) else float(v), rec[c])
                                    for v, c in zip(iou, CLASSES)) or \
                            not close(sb, x.get("share_boundary")) or \
                            not close(si, x.get("share_interior")):
                        bad.append(f"{key}: IoU, mIoU or a share doesn't recompute")
                    out[key] = {"q": q, "b": b, "i": i, "miou": miou,
                                "iou": dict(zip(CLASSES, iou.tolist())), "sb": sb, "si": si}
    want = {(f, s, c, d, f, a, e) for f in D.FOLDS for s in D.SEEDS for c, d in layout_keys()
            for a in ARMS for e in D.EVALUATION_EPOCHS}
    bad += [f"{k}: missing" for k in sorted(want - set(out))[:20]]
    bad += [f"{k}: not a key of the plan" for k in sorted(set(out) - want, key=str)[:20]]
    if bad:
        raise CheckFailed("R13", bad)
    return out


# estimands

def value(cell: dict, m: str):
    if m == "miou":
        return cell["miou"]
    if m == "share_boundary":
        return cell["sb"]
    if m == "share_interior":
        return cell["si"]
    v = cell["iou"][m.split(":", 1)[1]]
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def per_quarter(c: dict, combo: dict, m: str, ep: int, keys: list) -> dict:
    """A contrast per test quarter, averaged over the seeds, or None where any arm's score is
    undefined in any seed. The regional gain is the boundary share's contrast less the interior
    share's, within each seed."""
    out = {}
    for fold, cube, date in keys:
        per_seed = []
        for s in D.SEEDS:
            cl = {a: c[(fold, s, cube, date, fold, a, ep)] for a in combo}
            if m == "regional":
                vb = [value(cl[a], "share_boundary") for a in combo]
                vi = [value(cl[a], "share_interior") for a in combo]
                if None in vb or None in vi:
                    per_seed = None
                    break
                per_seed.append(sum(w * v for w, v in zip(combo.values(), vb))
                                - sum(w * v for w, v in zip(combo.values(), vi)))
            else:
                v = [value(cl[a], m) for a in combo]
                if None in v:
                    per_seed = None
                    break
                per_seed.append(sum(w * x for w, x in zip(combo.values(), v)))
        out[(fold, cube, date)] = None if per_seed is None else sum(per_seed) / len(per_seed)
    return out


def per_fold(qv: dict) -> tuple:
    """Each fold's mean over its quarters with a value, the quarters used and those left out."""
    vals, used, left = {}, {}, {}
    for f in D.FOLDS:
        mine = [(k, v) for k, v in qv.items() if k[0] == f]
        good = [v for _, v in mine if v is not None]
        vals[f] = sum(good) / len(good) if good else None
        used[f] = len(good)
        left[f] = [f"{k[1]} {k[2]}" for k, v in mine if v is None]
    return vals, used, left


def summary(fv: dict, used: dict | None = None, left: dict | None = None) -> dict:
    out = {"folds": {f: fv[f] for f in D.FOLDS}, "assessable": all(fv[f] is not None
                                                                   for f in D.FOLDS)}
    if out["assessable"]:
        v = np.array([fv[f] for f in D.FOLDS], np.float64)
        out.update(mean=float(v.mean()), min=float(v.min()), max=float(v.max()),
                   sd=float(v.std(ddof=1)), n_positive=int((v > 0).sum()),
                   n_negative=int((v < 0).sum()), n_zero=int((v == 0).sum()))
    else:
        out.update(mean=None, min=None, max=None, sd=None, n_positive=None, n_negative=None,
                   n_zero=None)
    if used is not None:
        out["quarters"] = used
        out["left_out"] = left
    return out


def halves_of(qv: dict, info: dict, keys: list) -> dict:
    """The contrast's mean over each fold's more heterogeneous half and its other half, among
    the quarters given, and each fold's difference; the halves as ranked over all 96. Each half
    carries, by fold, the quarters selected, used and left out as undefined."""
    vals = {"more": {}, "other": {}}
    used = {"more": {}, "other": {}}
    left = {"more": {}, "other": {}}
    selected = {"more": {}, "other": {}}
    for f in D.FOLDS:
        for h in ("more", "other"):
            mine = [k for k in keys if k[0] == f and info[(k[1], k[2], f)]["half"] == h]
            good = [qv[k] for k in mine if qv[k] is not None]
            vals[h][f] = sum(good) / len(good) if good else None
            used[h][f] = len(good)
            selected[h][f] = len(mine)
            left[h][f] = [f"{k[1]} {k[2]}" for k in mine if qv[k] is None]
    diff = {f: (vals["more"][f] - vals["other"][f]
                if vals["more"][f] is not None and vals["other"][f] is not None else None)
            for f in D.FOLDS}
    out = {h: {**summary(vals[h], used[h], left[h]), "selected": selected[h]}
           for h in ("more", "other")}
    out["difference"] = {**summary(diff, {f: used["more"][f] + used["other"][f]
                                          for f in D.FOLDS},
                                   {f: left["more"][f] + left["other"][f] for f in D.FOLDS}),
                         "by_half": {h: used[h] for h in ("more", "other")}}
    return out


def measures(c: dict) -> list:
    return ["miou"] + [f"iou:{k}" for k in CLASSES] + ["regional", "share_boundary",
                                                       "share_interior"]


def estimate_set(c: dict, info: dict, keys: list, ep: int) -> dict:
    """Every contrast and measure over the quarters given, at one epoch, per quarter."""
    out = {}
    for name, combo in {**CONTRASTS, **LEVELS}.items():
        for m in measures(c) if name in CONTRASTS else ["miou"]:
            qv = per_quarter(c, combo, m, ep, keys)
            fv, used, left = per_fold(qv)
            out[(name, m)] = {"by_quarter": qv, **summary(fv, used, left)}
        if name in CONTRASTS:
            out[(name, "halves")] = halves_of(out[(name, "miou")]["by_quarter"], info, keys)
    return out


POOLED = ("miou",) + tuple(f"iou:{k}" for k in CLASSES) + (
    "regional", "share_boundary", "share_interior", "halves:more", "halves:other")


def pooled_set(c: dict, info: dict, keys: list, ep: int) -> dict:
    """The pooled-confusion sensitivity over the quarters given: per fold, seed and arm one
    matrix summed over the fold's quarters, likewise for the boundary, the interior and each
    half; each score from its matrix (a share its trace over its total); contrasts per fold and
    seed; seeds averaged within a fold; folds equally. Every measure is reported, each arm's
    mIoU among them, with the quarters and pixels it rests on and None where undefined."""
    out = {}
    for name, combo in {**CONTRASTS, **LEVELS}.items():
        wanted = POOLED if name in CONTRASTS else ("miou",)
        acc = {m: {f: [] for f in D.FOLDS} for m in wanted}
        counts = {}
        for f in D.FOLDS:
            mine = [k for k in keys if k[0] == f]
            halves = {h: [k for k in mine if info[(k[1], k[2], f)]["half"] == h]
                      for h in ("more", "other")}
            counts[f] = {"quarters": len(mine), "seeds": len(D.SEEDS),
                         "more": len(halves["more"]), "other": len(halves["other"]),
                         "boundary_pixels": sum(sum(info[(k[1], k[2], f)]["boundary"])
                                                for k in mine),
                         "interior_pixels": sum(sum(info[(k[1], k[2], f)]["interior"])
                                                for k in mine)}
            if not mine:
                continue
            for s in D.SEEDS:
                vals = {m: 0.0 for m in wanted}
                ok = {m: True for m in wanted}
                for a, w in combo.items():
                    cl = {k: c[(f, s, k[1], k[2], f, a, ep)] for k in mine}
                    q, b, i = (sum(cl[k][r] for k in mine) for r in ("q", "b", "i"))
                    iou, miou = iou_from(q)
                    got = {"miou": miou, "share_boundary": share_of(b),
                           "share_interior": share_of(i)}
                    got["regional"] = (None if None in (got["share_boundary"],
                                                        got["share_interior"])
                                       else got["share_boundary"] - got["share_interior"])
                    for j, k in enumerate(CLASSES):
                        got[f"iou:{k}"] = None if np.isnan(iou[j]) else float(iou[j])
                    for h, hk in halves.items():
                        got[f"halves:{h}"] = iou_from(sum(cl[k]["q"] for k in hk))[1] \
                            if hk else None
                    for m in wanted:
                        if got[m] is None:
                            ok[m] = False
                        else:
                            vals[m] += w * got[m]
                for m in wanted:
                    acc[m][f].append(vals[m] if ok[m] else None)
        for m in wanted:
            fv = {f: (sum(v) / len(v) if v and None not in v else None)
                  for f, v in acc[m].items()}
            out[(name, m)] = {**summary(fv, {f: counts[f]["quarters"] for f in D.FOLDS},
                                        {f: ([] if fv[f] is not None else ["undefined"])
                                             for f in D.FOLDS}),
                              "support": counts}
        if name in CONTRASTS:
            fm, fo = out[(name, "halves:more")]["folds"], out[(name, "halves:other")]["folds"]
            out[(name, "halves:difference")] = {
                **summary({f: (fm[f] - fo[f] if fm[f] is not None and fo[f] is not None
                               else None) for f in D.FOLDS},
                          {f: counts[f]["quarters"] for f in D.FOLDS},
                          {f: [] for f in D.FOLDS}),
                "support": counts}
    return out


def flat(est: dict) -> dict:
    """Every summary of a set and method by (contrast, measure), the halves' parts as their own
    measures."""
    out = {}
    for (name, m), s in est.items():
        if m == "halves":
            for h in ("more", "other", "difference"):
                out[(name, f"halves:{h}")] = s[h]
        else:
            out[(name, m)] = s
    return out


def check_identities(est: dict) -> float:
    """R13's identities, in every quarter and every fold and summary value of every measure, to
    within 1e-12; where the three rest on different quarters, as an undefined score in one arm
    can make them, a fold's and the summary's values are compared only where the quarters
    agree."""
    worst = 0.0
    f_ = flat(est)
    for whole, a, b in IDENTITIES:
        for m in sorted({m for (n, m) in f_ if n == whole}):
            x, y, z = (f_[(n, m)] for n in (whole, a, b))
            pairs = []
            if "by_quarter" in x:
                pairs += [(x["by_quarter"][k], y["by_quarter"][k], z["by_quarter"][k])
                          for k in x["by_quarter"]]
            same = {f: (x.get("quarters") or {}).get(f) == (y.get("quarters") or {}).get(f)
                    == (z.get("quarters") or {}).get(f)
                    and (x.get("left_out") or {}).get(f) == (y.get("left_out") or {}).get(f)
                    == (z.get("left_out") or {}).get(f) for f in D.FOLDS}
            pairs += [(x["folds"][f], y["folds"][f], z["folds"][f]) for f in D.FOLDS
                      if same[f]]
            if all(same.values()):
                pairs += [(x["mean"], y["mean"], z["mean"])]
            for u, v, w in pairs:
                if None in (u, v, w):
                    continue
                d = abs(u - (v - w))
                worst = max(worst, d)
                if d > TOL:
                    raise CheckFailed("R13", f"{whole} isn't {a} minus {b} in {m}: {u!r}, "
                                             f"{v - w!r}")
    return worst


# expectations

def part(name: str, s: dict, sign: int = 1) -> dict:
    """One part, judged on the unrounded mean of the four fold values; assessable when each fold
    has a value."""
    folds = s["folds"]
    signs = {f: (None if v is None else (1 if v > 0 else -1 if v < 0 else 0))
             for f, v in folds.items()}
    holds = None if not s["assessable"] else (s["mean"] * sign > 0)
    return {"part": name, "inequality": "> 0" if sign > 0 else "< 0", "value": s["mean"],
            "holds": holds, "folds": folds, "fold_signs": signs,
            "folds_holding": sum(1 for v in folds.values() if v is not None and v * sign > 0),
            "threshold": D.THRESHOLD,
            "practical": None if s["mean"] is None else abs(s["mean"]) >= D.THRESHOLD}


def group_difference(est: dict, contrast: str) -> dict:
    """EX3 (b): the mean per-class ΔIoU over agriculture, forest_veg and soil less the mean over
    impervious and water, from each fold's values and from the headline values."""
    per = {k: est[(contrast, f"iou:{k}")] for k in CLASSES}
    folds = {}
    for f in D.FOLDS:
        va = [per[k]["folds"][f] for k in GROUP_A]
        vb = [per[k]["folds"][f] for k in GROUP_B]
        folds[f] = None if None in va + vb else sum(va) / len(va) - sum(vb) / len(vb)
    s = summary(folds)
    if s["assessable"]:
        head = (sum(per[k]["mean"] for k in GROUP_A) / len(GROUP_A)
                - sum(per[k]["mean"] for k in GROUP_B) / len(GROUP_B))
        if abs(head - s["mean"]) > TOL:
            raise CheckFailed("R13", f"{contrast}: the class groups' difference isn't linear")
    return s


def expectations(est: dict) -> list:
    rows = [
        ("EX1", [part("(a) F3 - F10, ΔmIoU", est[("pixels", "miou")]),
                 part("(b) the regional gain of F3 over F10", est[("pixels", "regional")]),
                 part("(c) F3 - F10 in the more heterogeneous half less the other half",
                      est[("pixels", "halves")]["difference"])]),
        ("EX2", [part("[(F10+S4) - F10] - [(F3+S4) - F3], ΔmIoU",
                      est[("the four bands by pixel size", "miou")])]),
        ("EX3", [part("(a) (F3+S10) - (F3+S4), ΔmIoU", est[("colors at 3 m", "miou")]),
                 part("(a) (F10+S10) - (F10+S4), ΔmIoU", est[("colors at 10 m", "miou")]),
                 part("(b) at 3 m: agriculture, forest_veg, soil over impervious, water",
                      group_difference(est, "colors at 3 m")),
                 part("(b) at 10 m: agriculture, forest_veg, soil over impervious, water",
                      group_difference(est, "colors at 10 m"))]),
        ("EX4", [part("[(F3+S10) - (F3+S4)] - [(F10+S10) - (F10+S4)], ΔmIoU",
                      est[("colors by pixel size", "miou")], sign=-1)]),
    ]
    out = []
    for name, parts in rows:
        if any(p["holds"] is False for p in parts):
            status = "not met"
        elif all(p["holds"] is True for p in parts):
            status = "met"
        else:
            status = "not assessable"
        out.append({"id": name, "status": status, "parts": parts})
    return out


# outputs

def fmt(v, threshold: float = D.THRESHOLD) -> str:
    """Three decimals where they show the judgment, more where three would hide it: 0 as 0, a
    nonzero value never as zero or with another sign, and never on the other side of, or equal
    to, the threshold of practical interest when it isn't."""
    if v is None:
        return "n/a"
    if v == 0:
        return "0"

    def side(x):
        return (x > 0) - (x < 0), (abs(x) > threshold) - (abs(x) < threshold)

    for d in range(3, 18):
        s = f"{v:+.{d}f}"
        if side(float(s)) == side(v):
            return s
    return f"{v:+.6e}"


def mark(name: str, v) -> str:
    """A contrast's value with '*' where it reaches the threshold of practical interest."""
    s = fmt(v)
    return s + "*" if name in CONTRASTS and v is not None and abs(v) >= D.THRESHOLD else s


def fold_rows(results: dict) -> list:
    rows = []
    for (setname, method, ep), est in results.items():
        for (name, m), s in est.items():
            if m == "halves":
                for part_, ss in (("more", s["more"]), ("other", s["other"]),
                                  ("difference", s["difference"])):
                    rows.append(_row(setname, method, ep, name, f"halves:{part_}", ss))
                continue
            rows.append(_row(setname, method, ep, name, m, s))
    return rows


def _row(setname, method, ep, name, m, s) -> dict:
    """One summary as a row: its fold values, the quarters each rests on (by half for a halves'
    difference; selected and used for a half), its summary, the threshold of practical interest
    beside a contrast's values, the pooled supports, and the quarters left out."""
    contrast = name in CONTRASTS
    r = {"set": setname, "method": method, "epoch": ep, "contrast": name, "measure": m}
    for f in D.FOLDS:
        v = s["folds"][f]
        r[f] = "" if v is None else repr(v)
        r[f"n_{f}"] = (s.get("quarters") or {}).get(f, "")
        for h in ("more", "other"):
            r[f"n_{h}_{f}"] = (s.get("by_half") or {}).get(h, {}).get(f, "")
        r[f"selected_{f}"] = (s.get("selected") or {}).get(f, "")
        r[f"practical_{f}"] = "" if not contrast or v is None else abs(v) >= D.THRESHOLD
    for k in ("mean", "min", "max", "sd", "n_positive", "n_negative", "n_zero"):
        r[k] = "" if s[k] is None else repr(s[k]) if isinstance(s[k], float) else s[k]
    r["assessable"] = s["assessable"]
    r["threshold"] = D.THRESHOLD if contrast else ""
    r["practical"] = "" if not contrast or s["mean"] is None else abs(s["mean"]) >= D.THRESHOLD
    r["support"] = json.dumps(s["support"], sort_keys=True) if "support" in s else ""
    left = {f: v for f, v in (s.get("left_out") or {}).items() if v}
    r["left_out"] = json.dumps(left) if left else ""
    return r


def cell_rows(c: dict, info: dict) -> list:
    rows = []
    for (fold, seed, cube, date, q, arm, ep), x in sorted(c.items()):
        i = info[(cube, date, q)]
        rows.append({"fold": fold, "seed": seed, "cube": cube, "date": date, "quarter": q,
                     "arm": arm, "epoch": ep, "miou": repr(x["miou"]),
                     **{f"iou_{k}": repr(x["iou"][k]) for k in CLASSES},
                     "share_boundary": "" if x["sb"] is None else repr(x["sb"]),
                     "share_interior": "" if x["si"] is None else repr(x["si"]),
                     "n_labelled": sum(i["labelled"]), "n_boundary": sum(i["boundary"]),
                     "n_interior": sum(i["interior"]),
                     **{f"sup_{k}": v for k, v in zip(CLASSES, i["labelled"])},
                     "boundary_share": f"{i['share'].numerator}/{i['share'].denominator}",
                     "half": i["half"], "rank": i["rank"], "covered_30": i["covered_30"],
                     **{f"labelled_window_{n}": v for n, v in zip(("30", "60", "90", "none"),
                                                                  i["windows"])}})
    return rows


def write_csv(path: Path, rows: list) -> None:
    fields = list(rows[0])
    for r in rows:
        fields += [k for k in r if k not in fields]
    path.write_bytes(S.csv_bytes(fields, rows))


def descriptive(info: dict, est: dict, records: dict, audit: dict) -> list:
    """The descriptive tables' summaries: the halves by place and month and F3 - F10 in each half
    by place; each class's share of pixels in the boundary band by place; coverage by window;
    the offsets per place; the range counts."""
    lines = []
    names = {p.cube: p.name for p in D.PLACES}
    lines.append("The halves (all 96 quarters a fold), quarters by place, more / other:")
    for f in D.FOLDS:
        by = collections.Counter((names[c], v["half"]) for (c, d, q), v in info.items()
                                 if q == f)
        lines.append(f"  {f}: " + ", ".join(f"{names[p.cube]} {by[(names[p.cube], 'more')]}/"
                                             f"{by[(names[p.cube], 'other')]}"
                                             for p in D.PLACES))
        months = collections.Counter((d[5:7], v["half"]) for (c, d, q), v in info.items()
                                     if q == f)
        lines.append("      by month: " + ", ".join(f"{m} {months[(m, 'more')]}/"
                                                    f"{months[(m, 'other')]}"
                                                    for m in sorted({k[0] for k in months})))
    qv = est[("pixels", "miou")]["by_quarter"]
    lines.append("F3 - F10, ΔmIoU, in each half by place (mean over quarters, all folds):")
    for p in D.PLACES:
        for h in ("more", "other"):
            mine = [(f, d, x) for (f, c, d), x in qv.items()
                    if c == p.cube and info[(c, d, f)]["half"] == h]
            v = [x for _, _, x in mine if x is not None]
            left = [f"{f} {d}" for f, d, x in mine if x is None]
            lines.append(f"  {p.name} {h}: {fmt(sum(v) / len(v)) if v else 'n/a'} "
                         f"({len(v)} quarters" + (f"; undefined in {left}" if left else "")
                         + ")")
    lines.append("Each class's labelled pixels in the boundary band, by place:")
    for p in D.PLACES:
        tot = [0] * K
        bnd = [0] * K
        for (c, d, q), v in info.items():
            if c == p.cube:
                tot = [a + b for a, b in zip(tot, v["labelled"])]
                bnd = [a + b for a, b in zip(bnd, v["boundary"])]
        lines.append(f"  {p.name}: " + ", ".join(f"{k} {100 * b / t:.1f}%" if t else f"{k} n/a"
                                                  for k, b, t in zip(CLASSES, bnd, tot)))
    w = [0, 0, 0, 0]
    for v in info.values():
        w = [a + b for a, b in zip(w, v["windows"])]
    lines.append("Labelled pixels of the 384 test quarters by window (30, 60, 90 days, none): "
                 + ", ".join(str(x) for x in w) + f" of {sum(w)}")
    lines.append("The offset per place (east, north in metres: median, smallest, largest):")
    for r in rows_of(records["offsets.csv"]):
        if r.get("summary") == "place":
            lines.append(f"  {names.get(r['cube'], r['cube'])}: {r['frames']} frames, east "
                         f"{r['east_m']}, north {r['north_m']}")
    rc = audit.get("range_counts", {})
    lines.append(f"Range counts: PF-SR below 1 and above 10,000 by band "
                 f"{rc.get('pf_sr_below_1_above_10000')}; Sentinel-2 below 0, above 1 and "
                 f"views, by place and band, in audit.json's build record")
    return lines


def report(results: dict, ex: list, info: dict, records: dict, build_audit: dict,
           checks: dict, worst: float, facts: dict | None = None) -> str:
    main = results[("all", "per quarter", D.PRIMARY_EPOCH)]
    out = [f"Post 4: {', '.join(f'{k} {v}' for k, v in checks.items())}",
           f"Identities: largest difference {worst:.1e} (tolerance {TOL:.0e})",
           f"Threshold of practical interest: ±{D.THRESHOLD:.3f}; a contrast's value marked * "
           f"reaches it in size",
           f"Operations without a deterministic implementation the runs reported: "
           f"{(facts or {}).get('nondeterministic_ops') or 'none'}", ""]

    def line(name, m="miou", est=main):
        s = est[(name, m)]
        f = " ".join(f"{k} {mark(name, v)}" for k, v in s["folds"].items())
        n = s.get("quarters")
        n = f"; quarters by fold {n}" if n else ""
        if not s["assessable"]:
            return f"  {name}: not assessable; folds {f}{n}"
        return (f"  {name}: {mark(name, s['mean'])} (folds {f}; min {fmt(s['min'])}, max "
                f"{fmt(s['max'])}, sd {s['sd']:.3f}; {s['n_positive']} positive, "
                f"{s['n_negative']} negative, {s['n_zero']} zero{n})")

    out.append("Epoch 120, all 384 test quarters, ΔmIoU:")
    out += [line(n) for n in ("primary", "colors at 10 m", "pixels with S4")]
    out += [line(n) for n in CONTRASTS if n not in ("primary", "colors at 10 m",
                                                    "pixels with S4")]
    out.append("Each arm's mIoU, for scale:")
    out += [line(n) for n in LEVELS]
    out.append("Per-class ΔIoU (mean of the four folds):")
    for n in CONTRASTS:
        out.append(f"  {n}: " + ", ".join(f"{k} {mark(n, main[(n, f'iou:{k}')]['mean'])}"
                                          for k in CLASSES))
    out.append("Regional gain (boundary share's contrast less the interior share's), and each "
               "region's own share difference:")
    for n in CONTRASTS:
        out.append(f"  {n}: {mark(n, main[(n, 'regional')]['mean'])}; boundary "
                   f"{mark(n, main[(n, 'share_boundary')]['mean'])}, interior "
                   f"{mark(n, main[(n, 'share_interior')]['mean'])}; quarters used by fold "
                   f"{main[(n, 'regional')]['quarters']}")
    out.append("Heterogeneity halves, ΔmIoU: more, other, difference (mean of the folds):")
    for n in CONTRASTS:
        h = main[(n, "halves")]
        out.append(f"  {n}: {mark(n, h['more']['mean'])}, {mark(n, h['other']['mean'])}, "
                   f"{mark(n, h['difference']['mean'])}; folds "
                   + " ".join(f"{f} {mark(n, v)}" for f, v in h["difference"]["folds"].items())
                   + "; quarters used, more / other, by fold "
                   + " ".join(f"{f} {h['more']['quarters'][f]}/{h['other']['quarters'][f]}"
                              for f in D.FOLDS))
    out.append("")
    out.append("Sensitivities, the primary, colors at 10 m and pixels with S4:")
    for (setname, method, ep), est in results.items():
        if (setname, method, ep) == ("all", "per quarter", D.PRIMARY_EPOCH):
            continue
        n = (f", quarters by fold {est[('primary', 'miou')]['quarters']}"
             if "quarters" in est[("primary", "miou")] else "")
        out.append(f" {setname}, {method}, epoch {ep}{n}:")
        out += [line(c, est=est) for c in ("primary", "colors at 10 m", "pixels with S4")]
    out.append("")
    out.append("Expectations (epoch 120, all 384 test quarters):")
    for e in ex:
        out.append(f"  {e['id']}: {e['status']}")
        for p in e["parts"]:
            v = fmt(p["value"])
            out.append(f"    {p['part']} {p['inequality']}: {v}, holds {p['holds']}, in "
                       f"{p['folds_holding']} of 4 folds")
    out.append("")
    out.append("Descriptive:")
    out += ["  " + x for x in descriptive(info, main, records, build_audit)]
    return "\n".join(out) + "\n"


def analyse(runs_dir: Path = D.RUNS, out: Path = D.RUNS, git=S.git_state,
            require_plan: bool = True, windows: Path = None, tracked=None,
            build_dir: Path | None = None, log=print) -> dict:
    """A counted analysis needs git, the plan, a build and twelve runs whose identities bind to
    each other; a reproduction runs without the plan and records that."""
    t0 = time.time()
    runs_dir, out = Path(runs_dir), Path(out)
    build_dir = Path(build_dir or runs_dir)
    existing = [n for n in OUTPUTS if (out / n).exists()]
    if existing:
        raise CheckFailed("outputs", f"{existing} already exist; remove them to rerun")
    if require_plan and not git:
        raise CheckFailed("R14", "a counted analysis needs git; a reproduction runs with "
                                 "--without-plan")
    state = git() if git else {"commit": None, "clean": None, "git": "not used"}
    if git:
        S.check_commit(state, "before the analysis")
    S.check_imported()
    code = {S.relative(f, D.REPO): S.sha256(f) for f in CODE_FILES}
    plan = B.plan_state()
    if require_plan and plan == B.ABSENT:
        raise CheckFailed("R14", "the plan is absent; a reproduction runs with --without-plan")
    if not require_plan and plan != B.ABSENT:
        raise CheckFailed("R14", "a reproduction runs from a copy without the plan, and this "
                                 "copy has it")
    build_audit, audit_sha, records = read_build(build_dir, plan)
    windows = Path(windows or D.REFERENCES["windows"])
    windows_raw = windows.read_bytes()
    if S.sha256_bytes(windows_raw) != (build_audit.get("references_sha256") or {}).get(
            "windows"):
        raise CheckFailed("R14", "windows.csv isn't the bytes the build read")
    if git:
        untracked = (tracked or untracked_files)(
            [build_dir / n for n in BUILD_RECORDS + ("build_audit.json",)]
            + [runs_dir / f"{f}_s{s}.json" for f in D.FOLDS for s in D.SEEDS])
        if untracked:
            raise CheckFailed("commit", f"records not committed: {untracked}")
    rec_sha = {n: S.sha256_bytes(b) for n, b in records.items()}
    identity = {"build_audit_sha256": audit_sha, "inputs_sha256": rec_sha["inputs.sha256"],
                "frames_sha256": rec_sha["frames.sha256"],
                "boundary_sha256": rec_sha["boundary.csv"],
                "commit": (build_audit.get("git") or {}).get("commit"),
                "code_sha256": build_audit.get("code_sha256")}
    frames = {name: h for h, name in (line.split("  ", 1) for line in
                                      records["frames.sha256"].decode().splitlines())}
    runs = load_runs(runs_dir)
    facts = check_runs(runs, plan, {"identity": identity, "records": rec_sha, "frames": frames},
                       require_plan)
    info = quarter_info(records, windows_raw)
    c = cells(runs, info)
    all_keys = [(f, cube, date) for f in D.FOLDS for cube, date in layout_keys()]
    subset = [k for k in all_keys if info[(k[1], k[2], k[0])]["covered_30"]]
    results = {}
    for setname, keys in (("all", all_keys), ("covered_30", subset)):
        for ep in D.EVALUATION_EPOCHS:
            results[(setname, "per quarter", ep)] = estimate_set(c, info, keys, ep)
            results[(setname, "pooled", ep)] = pooled_set(c, info, keys, ep)
    worst = max(check_identities(est) for (s, m, e), est in results.items()
                if m == "per quarter")
    ex = expectations(results[("all", "per quarter", D.PRIMARY_EPOCH)])
    checks = {"R12": "passed", "R13": "passed", "R14": "passed" if require_plan else
              "reproduction: records bound to each other; the plan not applicable"}
    tmp = out / f".writing-{os.getpid()}"
    tmp.mkdir(parents=True)
    try:
        write_csv(tmp / "cell_level.csv", cell_rows(c, info))
        write_csv(tmp / "fold_level.csv", fold_rows(results))
        (tmp / "analysis.txt").write_text(report(results, ex, info, records, build_audit,
                                                 checks, worst, facts))
        (tmp / "expectations.json").write_bytes(S.json_bytes({"expectations": ex}))
        if git:
            after = git()
            S.check_commit(after, "before writing")
            if after["commit"] != state["commit"]:
                raise CheckFailed("R14", "the code changed during the analysis")
        if {S.relative(f, D.REPO): S.sha256(f) for f in CODE_FILES} != code:
            raise CheckFailed("R14", "the code files changed during the analysis")
        audit = {"checks": checks, "plan_sha256": plan, "reproduction": not require_plan,
                 "code": {**state, "files": code},
                 "nondeterministic_ops": facts["nondeterministic_ops"],
                 "commits": {"build": identity["commit"], "training": facts["commit"],
                             "analysis": state.get("commit")},
                 "code_files": {"build": build_audit.get("code_sha256"),
                                "training": facts["code_files"], "analysis": code},
                 "launcher": facts["launcher"], "gpu": facts["gpu"],
                 "build_audit_sha256": audit_sha, "build_records_sha256": rec_sha,
                 "windows_sha256": S.sha256_bytes(windows_raw),
                 "runs_sha256": {r["name"]: r["sha256"] for r in runs.values()},
                 "range_counts": build_audit.get("range_counts"),
                 "identities_largest_difference": worst, "software": S.versions(),
                 "seconds": round(time.time() - t0, 1)}
        (tmp / "audit.json").write_bytes(S.json_bytes(audit))
        for n in OUTPUTS:
            os.replace(tmp / n, out / n)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"every check passed; {len(OUTPUTS)} files written")
    return {"results": results, "expectations": ex, "audit": audit, "cells": c, "info": info}


def untracked_files(paths, root: Path = D.REPO) -> list:
    import subprocess
    out = []
    for p in paths:
        r = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", "--",
                            str(Path(p).resolve())], capture_output=True, text=True)
        if r.returncode != 0:
            out.append(Path(p).name)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--without-git", action="store_true")
    ap.add_argument("--without-plan", action="store_true",
                    help="a reproduction from a copy without the plan, recorded as such")
    a = ap.parse_args(argv)
    folder = D.RUNS / "reproduction" if a.without_plan else D.RUNS
    try:
        analyse(runs_dir=folder, out=folder, git=None if a.without_git else S.git_state,
                require_plan=not a.without_plan, build_dir=D.RUNS)
    except CheckFailed as e:
        print(f"stopped: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
