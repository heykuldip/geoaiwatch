"""The estimands of the real-days post, from the twelve runs, with checks R10 to R12.

    python posts/2026-12-real-days/scripts/real_days_analysis.py

Each run file is read once. A contrast A - B is taken within each test quarter and averaged over
the three seeds; the quarters of a fold weigh equally; the four fold values are reported with
their mean, smallest, largest, standard deviation (divisor n - 1) and how many are positive, and
the headline is their mean. Nothing is written unless every check passes.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_days_build as B  # noqa: E402
import real_days_design as D  # noqa: E402

CheckFailed = B.CheckFailed
ARMS = tuple(a for a, _ in D.ARMS)
CONTRASTS = (("h30", "baseline"), ("h60", "baseline"), ("h90", "baseline"), ("h60", "h30"),
             ("h90", "h60"))
INCREMENTS = (("h30", "baseline"), ("h60", "h30"), ("h90", "h60"))
RATES = ("agriculture_to_forest_veg", "forest_veg_to_agriculture")
OUTPUTS = ("cell_level.csv", "fold_level.csv", "analysis.txt", "expectations.json", "audit.json")
CODE_FILES = (Path(__file__), Path(B.__file__), Path(D.__file__)) + B.SHARED
TRAINING_FILES = (Path(__file__).with_name("real_days_train.py"), Path(B.__file__),
                  Path(D.__file__)) + B.SHARED
BUILD_CHECKS = {f"R{i}": "passed" for i in range(1, 8)}
REFERENCE_KEYS = ("windows", "block_coverage", "label_cells", "screen_result")
SHA_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
TRAIN_SETTINGS = {"recess": D.RECESS, "crop": D.CROP, "crops_per_frame": D.CROPS_PER_FRAME,
                  "batch": D.BATCH, "batches_per_epoch": D.BATCHES_PER_EPOCH,
                  "epochs": D.EPOCHS, "eval_epochs": list(D.EVAL_EPOCHS), "lr": D.LR,
                  "weight_decay": D.WEIGHT_DECAY, "max_frames": None, "max_batches": None,
                  "smoke": False}


def name(a: str, b: str) -> str:
    return f"{a} - {b}"


# reading and checking (R10, R11, R12)

def load_runs(folder: Path) -> dict:
    """R10, R11: the twelve fold and seed files, each read once, and nothing else."""
    want = {f"{f}_s{s}.json": (f, s) for f in D.FOLDS for s in D.SEEDS}
    found = sorted(p.name for p in Path(folder).glob("*_s*.json"))
    problems = [f"{n} missing" for n in sorted(set(want) - set(found))]
    problems += [f"{n} isn't a run of the plan" for n in sorted(set(found) - set(want))]
    if problems:
        raise CheckFailed("R11", problems)
    runs = {}
    for n, key in want.items():
        raw = (Path(folder) / n).read_bytes()
        try:
            rec = json.loads(raw, parse_constant=refuse_constant)
        except ValueError as e:
            raise CheckFailed("R11", f"{n}: {e}") from e
        runs[key] = {"record": rec, "sha256": hashlib.sha256(raw).hexdigest()}
    return runs


def refuse_constant(name):
    raise ValueError(f"{name} isn't a number the runs record")


def check_runs(runs: dict, design, frames: list, manifest_sha: str, inputs_sha: str,
               require_plan: bool = True) -> dict:
    """R10 and R12 on what each run records about itself. A run that counts records its commit,
    a clean tree, every training code file's SHA-256, the launcher and the four arms' weights;
    a reproduction records the code files."""
    bad = []
    gpus, code, commits, launchers, starts = set(), set(), set(), set(), {}
    files_want = {B.relative(f, D.REPO) for f in TRAINING_FILES}
    for (fold, seed), r in runs.items():
        rec = r["record"]
        tag = f"{fold}_s{seed}"
        if (rec.get("fold"), rec.get("seed")) != (fold, seed):
            bad.append(f"{tag}: records fold {rec.get('fold')} and seed {rec.get('seed')}")
        if rec.get("smoke") is not False:
            bad.append(f"{tag}: a smoke run")
        if rec.get("settings") != TRAIN_SETTINGS:
            bad.append(f"{tag}: settings {rec.get('settings')}")
        if rec.get("classes") != list(design.classes) or rec.get("arms") != dict(D.ARMS):
            bad.append(f"{tag}: classes {rec.get('classes')} or arms {rec.get('arms')}")
        hist = rec.get("history", [])
        if [h.get("epoch") for h in hist] != list(range(1, D.EPOCHS + 1)) or \
                {h.get("batches") for h in hist} != {D.BATCHES_PER_EPOCH} or \
                rec.get("steps") != D.EPOCHS * D.BATCHES_PER_EPOCH:
            bad.append(f"{tag}: not {D.EPOCHS} epochs of {D.BATCHES_PER_EPOCH} batches")
        if sorted(rec.get("evaluations", {})) != sorted(str(e) for e in D.EVAL_EPOCHS) or \
                any(v is None for v in rec.get("evaluations", {}).values()):
            bad.append(f"{tag}: evaluations at {sorted(rec.get('evaluations', {}))}")
        if [tuple(k) for k in rec.get("frames", [])] != frames:
            bad.append(f"{tag}: not the design's frames")
        if rec.get("checks") != {"R8": "passed", "R9": "passed", "R10": "passed"}:
            bad.append(f"{tag}: checks {rec.get('checks')}")
        if rec.get("store_manifest_sha256") != manifest_sha:
            bad.append(f"{tag}: another store manifest")
        if rec.get("inputs_sha256") != inputs_sha:
            bad.append(f"{tag}: another list of dataset files")
        plan = rec.get("plan", {})
        if require_plan and plan != {"plan": D.PLAN_SHA256, "amendments": D.AMENDMENTS_SHA256}:
            bad.append(f"{tag}: plan {plan}")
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
            if set(w) != {a for a, _ in D.ARMS} or not all(
                    SHA_RE.fullmatch(str(v.get("sha256"))) for v in w.values()):
                bad.append(f"{tag}: the four arms' weights aren't recorded")
        starts.setdefault(seed, set()).add(rec.get("start_sha256"))
        gpus.add(rec.get("gpu"))
        code.add(json.dumps(files, sort_keys=True))
        commits.add(c.get("commit"))
        launchers.add(c.get("launcher"))
    if len(gpus) != 1 or "cpu" in gpus or None in gpus:
        bad.append(f"GPU models {sorted(map(str, gpus))}, not one")
    if len(code) != 1 or len(launchers) != 1 or (require_plan and len(commits) != 1):
        bad.append("the runs ran different code, launchers or commits")
    for seed, s in sorted(starts.items()):
        if len(s) != 1 or None in s:
            bad.append(f"seed {seed}: the four folds' starts differ or aren't recorded")
    if bad:
        raise CheckFailed("R10", bad)
    return {"gpu": gpus.pop(), "code_files": json.loads(code.pop()), "commit": commits.pop(),
            "launcher": launchers.pop()}


def same_code(stages: dict) -> list:
    """Files that two stages both hashed, with different SHA-256; each stage's record is checked
    complete before this is called, so the files shared are known ones."""
    out, names = [], list(stages)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out += [f"{f}: {a} and {b} differ" for f in B.differing(stages[a], stages[b])]
    return out


def quarter_info(audit: dict, design, refs: dict) -> dict:
    """Each test quarter's status, coverage and labelled pixels by class, from the build: exactly
    the design's keys, once each, with the support floor; each key's status and coverage in all
    three blocks those of the gap-filling post's tables, read from the bytes the build read; and
    the design's totals."""
    want = {(p.cube, d.isoformat(), q) for p in design.places for d in design.label_dates
            for q, _, _ in design.quarters}
    out, bad = {}, []
    statuses = {s for s, _ in design.statuses}
    for f in audit.get("frames", []):
        for q in f.get("quarters", []):
            k = (f.get("cube"), f.get("date"), q.get("quarter"))
            if k in out:
                bad.append(f"{k}: repeated")
            out[k] = q
            sup = q.get("support")
            if not isinstance(sup, list) or len(sup) != len(design.classes) or \
                    any(not isinstance(n, int) or n < design.min_support for n in sup):
                bad.append(f"{k}: support {sup}")
            if q.get("status") not in statuses or not isinstance(q.get("covered_all"), bool):
                bad.append(f"{k}: status {q.get('status')}, covered {q.get('covered_all')}")
            elif k in refs["label_cells"] and k in refs["block_coverage"] and (
                    q["status"] != B.status_of(refs["label_cells"][k])
                    or q["covered_all"] != B.covered_all_of(refs["block_coverage"][k])):
                bad.append(f"{k}: status {q['status']} and covered {q['covered_all']} aren't the "
                           "tables'")
    bad += [f"{k}: missing" for k in sorted(want - set(out))[:20]]
    bad += [f"{k}: not a key of the design" for k in sorted(set(out) - want)[:20]]
    if not bad:
        got = {s: sum(q["status"] == s for q in out.values()) for s in statuses}
        if got != dict(design.statuses) or \
                sum(q["covered_all"] for q in out.values()) != design.n_covered_all:
            bad.append(f"statuses {got} and {sum(q['covered_all'] for q in out.values())} "
                       f"covered in all blocks, not the design's")
    if bad:
        raise CheckFailed("R11", bad)
    return out


def iou_from(cm: np.ndarray) -> tuple:
    tp = np.diag(cm).astype(float)
    sup, prd = cm.sum(1).astype(float), cm.sum(0).astype(float)
    union = sup + prd - tp
    iou = np.where(union > 0, tp / np.where(union > 0, union, 1), np.nan)
    miou = float(iou.mean()) if (sup > 0).all() else None
    return iou, miou


def cells(runs: dict, design, info: dict) -> dict:
    """R11: one record per fold, seed, place, date, quarter, arm and epoch, each confusion
    matrix's rows summing to the quarter's labelled pixels by class, and its IoU and mIoU
    recomputing from it."""
    classes = list(design.classes)
    out, bad = {}, []
    for (fold, seed), r in runs.items():
        for ep, by_arm in r["record"]["evaluations"].items():
            if sorted(by_arm) != sorted(ARMS):
                bad.append(f"{fold}_s{seed} epoch {ep}: arms {sorted(by_arm)}")
                continue
            for arm, rows in by_arm.items():
                for x in rows:
                    key = (fold, seed, x["cube"], x["date"], x["quarter"], arm, int(ep))
                    if x["quarter"] != fold:
                        bad.append(f"{key}: a quarter other than the fold's")
                    if key in out:
                        bad.append(f"{key}: repeated")
                    raw = x.get("confusion")
                    if not counts_matrix(raw, len(classes)):
                        bad.append(f"{key}: the confusion matrix isn't {len(classes)} rows of "
                                   f"{len(classes)} counts")
                        continue
                    cm = np.array(raw, np.int64)
                    q = info.get((x["cube"], x["date"], x["quarter"]))
                    if q is None or cm.sum(1).tolist() != q["support"] or \
                            x.get("labelled") != int(cm.sum()):
                        bad.append(f"{key}: row sums {cm.sum(1).tolist()} aren't the labels'")
                    iou, miou = iou_from(cm)
                    rec = x.get("iou")
                    if not isinstance(rec, dict) or list(rec) != classes or not all(
                            unit(v) for v in rec.values()) or not unit(x.get("miou")) or \
                            miou is None or abs(miou - x["miou"]) > 1e-12 or \
                            not np.allclose(iou, [rec[c] for c in classes], rtol=0, atol=1e-12):
                        bad.append(f"{key}: IoU or mIoU doesn't recompute")
                    sup = cm.sum(1)
                    rates = {}
                    for pair in RATES:
                        a, b = pair.split("_to_")
                        i, j = classes.index(a), classes.index(b)
                        rates[pair] = cm[i, j] / sup[i] if sup[i] else np.nan
                    out[key] = {"cm": cm, "miou": miou,
                                "iou": dict(zip(classes, iou.tolist())), "rates": rates}
    want = {(f, s, cube, date, f, a, e)
            for f in D.FOLDS for s in D.SEEDS for (cube, date, q) in info if q == f
            for a in ARMS for e in D.EVAL_EPOCHS}
    bad += [f"{k}: missing" for k in sorted(want - set(out))[:20]]
    bad += [f"{k}: not a key of the design" for k in sorted(set(out) - want)[:20]]
    if bad:
        raise CheckFailed("R11", bad)
    return out


def counts_matrix(raw, k: int) -> bool:
    """k rows of k integer counts, none negative, as JSON holds them."""
    return isinstance(raw, list) and len(raw) == k and all(
        isinstance(row, list) and len(row) == k and all(
            type(v) is int and v >= 0 for v in row) for row in raw)


def unit(v) -> bool:
    return isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0 or v in (0, 1)


# estimands

def measure(cell: dict, m: str) -> float:
    if m == "miou":
        return cell["miou"]
    kind, what = m.split(":")
    return cell["iou"][what] if kind == "iou" else cell["rates"][what]


def per_quarter(c: dict, m: str, a: str, b: str | None, ep: int, keys) -> dict:
    """A - B (or A alone) per test quarter, averaged over the seeds."""
    out = {}
    for fold, cube, date in keys:
        v = [measure(c[(fold, s, cube, date, fold, a, ep)], m)
             - (measure(c[(fold, s, cube, date, fold, b, ep)], m) if b else 0.0)
             for s in D.SEEDS]
        out[(fold, cube, date)] = sum(v) / len(v)
    return out


def per_fold(qv: dict) -> dict:
    out = {}
    for f in D.FOLDS:
        v = [x for (fold, _, _), x in qv.items() if fold == f]
        out[f] = sum(v) / len(v)
    return out


def summary(fv: dict) -> dict:
    v = np.array([fv[f] for f in D.FOLDS], np.float64)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
            "sd": float(v.std(ddof=1)), "n_positive": int((v > 0).sum()),
            "folds": {f: float(fv[f]) for f in D.FOLDS}}


def pooled(c: dict, a: str, b: str, ep: int, keys, classes) -> dict:
    """The pooled-confusion sensitivity: one matrix per fold, seed and arm, summed over the fold's
    test quarters; contrasts per fold and seed; seeds averaged within a fold."""
    out = {}
    for f in D.FOLDS:
        per_seed = []
        for s in D.SEEDS:
            ma, mb = (sum(c[(f, s, cube, date, f, arm, ep)]["cm"] for fold, cube, date in keys
                          if fold == f) for arm in (a, b))
            (ia, xa), (ib, xb) = iou_from(ma), iou_from(mb)
            per_seed.append({"miou": xa - xb, **{f"iou:{k}": float(ia[i] - ib[i])
                                                for i, k in enumerate(classes)}})
        out[f] = {k: sum(p[k] for p in per_seed) / len(per_seed) for k in per_seed[0]}
    return out


@dataclasses.dataclass
class Results:
    fold_rows: list
    summaries: dict          # (set, epoch, contrast, measure) -> summary
    pooled: dict             # (epoch, contrast) -> {fold: {measure: value}}
    status: dict             # (contrast, measure, status) -> {value, n, by_fold, by_place}
    increments_check: float


def estimate(c: dict, info: dict, design) -> Results:
    classes = list(design.classes)
    all_keys = sorted({(k[0], k[2], k[3]) for k in c})
    covered = [k for k in all_keys if info[(k[1], k[2], k[0])]["covered_all"]]
    measures = ["miou"] + [f"iou:{k}" for k in classes]
    rows, summaries, worst = [], {}, 0.0
    for set_name, keys in (("all", all_keys), ("covered_all", covered)):
        for ep in D.EVAL_EPOCHS:
            qcache = {}
            for a, b in CONTRASTS:
                for m in measures + [f"rate:{r}" for r in RATES]:
                    qv = per_quarter(c, m, a, b, ep, keys)
                    qcache[(a, b, m)] = qv
                    fv = per_fold(qv)
                    summaries[(set_name, ep, name(a, b), m)] = summary(fv)
                    rows += [{"aggregation": "quarter", "set": set_name, "epoch": ep,
                              "contrast": name(a, b), "measure": m, "fold": f,
                              "n_quarters": sum(1 for k in keys if k[0] == f),
                              "value": repr(fv[f])} for f in D.FOLDS]
            for arm in ARMS:
                for r in RATES:
                    fv = per_fold(per_quarter(c, f"rate:{r}", arm, None, ep, keys))
                    summaries[(set_name, ep, arm, f"rate:{r}")] = summary(fv)
                    rows += [{"aggregation": "quarter", "set": set_name, "epoch": ep,
                              "contrast": arm, "measure": f"rate:{r}", "fold": f,
                              "n_quarters": sum(1 for k in keys if k[0] == f),
                              "value": repr(fv[f])} for f in D.FOLDS]
            for m in measures + [f"rate:{r}" for r in RATES]:
                total = qcache[("h90", "baseline", m)]
                parts = [qcache[(a, b, m)] for a, b in INCREMENTS]
                for k in total:
                    worst = max(worst, abs(sum(p[k] for p in parts) - total[k]))
                fsum = [per_fold(p) for p in parts]
                ft = per_fold(total)
                for f in D.FOLDS:
                    worst = max(worst, abs(sum(x[f] for x in fsum) - ft[f]))
                worst = max(worst, abs(sum(summary(x)["mean"] for x in fsum)
                                       - summary(ft)["mean"]))
    pool = {}
    for ep in D.EVAL_EPOCHS:
        for a, b in CONTRASTS:
            pool[(ep, name(a, b))] = pooled(c, a, b, ep, all_keys, classes)
            rows += [{"aggregation": "pooled", "set": "all", "epoch": ep,
                      "contrast": name(a, b), "measure": m, "fold": f,
                      "n_quarters": sum(1 for k in all_keys if k[0] == f),
                      "value": repr(v)} for f, d in pool[(ep, name(a, b))].items()
                     for m, v in d.items()]
        for m in measures:
            for f in D.FOLDS:
                parts = [pool[(ep, name(a, b))][f][m] for a, b in INCREMENTS]
                worst = max(worst, abs(sum(parts) - pool[(ep, "h90 - baseline")][f][m]))
            means = [np.mean([pool[(ep, name(a, b))][f][m] for f in D.FOLDS])
                     for a, b in INCREMENTS]
            worst = max(worst, abs(sum(means) - np.mean(
                [pool[(ep, "h90 - baseline")][f][m] for f in D.FOLDS])))
    status = {}
    places = {p.cube: p.name for p in design.places}
    for a, b in CONTRASTS:
        for m in measures:
            qv = per_quarter(c, m, a, b, D.PRIMARY_EPOCH, all_keys)
            for st, _ in design.statuses:
                ks = [k for k in all_keys if info[(k[1], k[2], k[0])]["status"] == st]
                status[(name(a, b), m, st)] = {
                    "value": sum(qv[k] for k in ks) / len(ks) if ks else None, "n": len(ks),
                    "by_fold": {f: sum(1 for k in ks if k[0] == f) for f in D.FOLDS},
                    "by_place": {places[cube]: sum(1 for k in ks if k[1] == cube)
                                 for cube in places}}
                x = status[(name(a, b), m, st)]
                rows.append({"aggregation": f"status:{st}", "set": "all",
                             "epoch": D.PRIMARY_EPOCH, "contrast": name(a, b), "measure": m,
                             "fold": "pooled", "n_quarters": x["n"], "value": repr(x["value"])})
    for m in measures:
        for st, _ in design.statuses:
            parts = [status[(name(a, b), m, st)]["value"] for a, b in INCREMENTS]
            total = status[("h90 - baseline", m, st)]["value"]
            if total is not None:
                worst = max(worst, abs(sum(parts) - total))
    if worst > 1e-12:
        raise CheckFailed("R11", f"the increments differ from H90 - Baseline by {worst}")
    return Results(rows, summaries, pool, status, worst)


def expectations(res: Results, classes) -> list:
    s = res.summaries
    ep = D.PRIMARY_EPOCH

    def fold(key, f):
        return s[key]["folds"][f]

    out = []
    keys = [("all", ep, name(a, "baseline"), "miou") for a in ("h30", "h60", "h90")]
    v = {k[2]: s[k]["mean"] for k in keys}
    out.append({"met": all(x > 0 for x in v.values()), "values": v,
                "judged": "each > 0",
                "folds_holding": sum(all(fold(k, f) > 0 for k in keys) for f in D.FOLDS)})
    k = ("all", ep, "h90 - baseline", "miou")
    out.append({"met": s[k]["mean"] >= D.THRESHOLD, "values": {k[2]: s[k]["mean"]},
                "judged": f">= {D.THRESHOLD}",
                "folds_holding": sum(fold(k, f) >= D.THRESHOLD for f in D.FOLDS)})
    keys = [("all", ep, name(a, b), "miou") for a, b in INCREMENTS]
    v = [s[k]["mean"] for k in keys]
    out.append({"met": v[0] > v[1] > v[2],
                "values": {"first": v[0], "second": v[1], "third": v[2]},
                "judged": "first > second > third",
                "folds_holding": sum(fold(keys[0], f) > fold(keys[1], f) > fold(keys[2], f)
                                     for f in D.FOLDS)})
    keys = [("all", ep, "h90 - baseline", f"iou:{c}") for c in ("agriculture", "forest_veg")]
    v = {k[3]: s[k]["mean"] for k in keys}
    out.append({"met": all(x >= D.THRESHOLD for x in v.values()), "values": v,
                "judged": f"each >= {D.THRESHOLD}",
                "folds_holding": sum(all(fold(k, f) >= D.THRESHOLD for k in keys)
                                     for f in D.FOLDS)})
    return [{"id": i, "statement": st, **x} for (i, st), x in zip(D.EXPECTATIONS, out)]


# writing

def cell_rows(c: dict, info: dict, design) -> list:
    places = {p.cube: p.name for p in design.places}
    rows = []
    for key in sorted(c):
        fold, seed, cube, date, quarter, arm, ep = key
        q, x = info[(cube, date, quarter)], c[key]
        rows.append({"fold": fold, "seed": seed, "cube": cube, "place": places[cube],
                     "date": date, "quarter": quarter, "arm": arm, "epoch": ep,
                     "status": q["status"], "covered_all": "true" if q["covered_all"] else "false",
                     **{f"covered_{a}_{b}": n for (a, b), n in zip(design.blocks, q["covered"])},
                     "n_labelled": int(x["cm"].sum()),
                     **{f"n_{k}": int(n) for k, n in zip(design.classes, q["support"])},
                     "miou": repr(x["miou"]),
                     **{f"iou_{k}": repr(v) for k, v in x["iou"].items()},
                     **{f"rate_{k}": repr(float(v)) for k, v in x["rates"].items()},
                     "confusion": json.dumps(x["cm"].tolist(), separators=(",", ":"))})
    return rows


def fmt3(v) -> str:
    return "n/a" if v is None else f"{v:+.3f}"


def report(res: Results, ex: list, design, checks: dict) -> str:
    s, ep = res.summaries, D.PRIMARY_EPOCH
    lines = ["Post 3: what real days add", "",
             f"{design.n_frames} frames, {design.n_quarters} test quarters; contrasts within "
             "each test quarter, averaged over seeds 0, 1 and 2; quarters equal within a fold; "
             "the headline is the mean of the four fold values. * marks a contrast of IoU or "
             f"mIoU whose mean, unrounded, is at least {D.THRESHOLD} in size.", ""]

    def block(title, keys):
        lines.append(title)
        lines.append(f"{'contrast':<18}{'measure':<26}{'mean':>8} {'min':>8}{'max':>8}"
                     f"{'sd':>8}  positive  NW NE SW SE")
        for k in keys:
            x = s[k]
            folds = " ".join(f"{x['folds'][f]:+.3f}" for f in D.FOLDS)
            mark = "*" if " - " in k[2] and not k[3].startswith("rate:") and \
                abs(x["mean"]) >= D.THRESHOLD else " "
            lines.append(f"{k[2]:<18}{k[3]:<26}{x['mean']:>+8.3f}{mark}{x['min']:>+8.3f}"
                         f"{x['max']:>+8.3f}{x['sd']:>8.3f}  {x['n_positive']}/4      {folds}")
        lines.append("")

    measures = ["miou"] + [f"iou:{c}" for c in design.classes]
    block(f"PRIMARY: H90 - Baseline, epoch {ep}, all test quarters",
          [("all", ep, "h90 - baseline", m) for m in measures])
    block(f"SECONDARY: every contrast, epoch {ep}, all test quarters",
          [("all", ep, name(a, b), m) for a, b in CONTRASTS for m in measures])
    block(f"Confusion rates by arm and their differences, epoch {ep}",
          [("all", ep, x, f"rate:{r}") for x in ARMS + tuple(name(a, b) for a, b in CONTRASTS)
           for r in RATES])
    for e in D.EVAL_EPOCHS:
        if e != ep:
            block(f"SENSITIVITY: epoch {e}, all test quarters",
                  [("all", e, name(a, b), "miou") for a, b in CONTRASTS])
    block(f"SENSITIVITY: the {design.n_covered_all} test quarters covered in all three blocks, "
          f"epoch {ep}", [("covered_all", ep, name(a, b), m) for a, b in CONTRASTS
                          for m in measures])
    counts = {r["fold"]: r["n_quarters"] for r in res.fold_rows if r["set"] == "covered_all"}
    lines += [f"quarters covered in all three blocks by fold: {counts}", ""]
    lines.append(f"SENSITIVITY: pooled confusion, epoch {ep}")
    for a, b in CONTRASTS:
        d = res.pooled[(ep, name(a, b))]
        for m in measures:
            v = [d[f][m] for f in D.FOLDS]
            lines.append(f"{name(a, b):<18}{m:<26}mean {np.mean(v):+.3f}  folds "
                         + " ".join(f"{x:+.3f}" for x in v))
    lines += ["", f"DESCRIPTIVE: by label-date status, epoch {ep}, pooled across folds"]
    for a, b in CONTRASTS:
        for st, _ in design.statuses:
            x = res.status[(name(a, b), "miou", st)]
            lines.append(f"{name(a, b):<18}{st:<17}{fmt3(x['value']):>8}  n {x['n']:>3}  "
                         f"by fold {x['by_fold']}  by place {x['by_place']}")
    lines += ["", "EXPECTATIONS, epoch 120, judged on unrounded fold means"]
    for e in ex:
        vals = ", ".join(f"{k} {v!r}" for k, v in e["values"].items())
        lines.append(f"{e['id']}: {'met' if e['met'] else 'not met'} ({vals}; "
                     f"{e['judged']}; holds in {e['folds_holding']} of 4 folds)")
    lines += ["", f"increments against H90 - Baseline: largest difference "
                  f"{res.increments_check:.1e}", "checks: " + ", ".join(
                      f"{k} {v}" for k, v in checks.items())]
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def analyse(design, runs_dir: Path, out: Path, refs: dict = None, git=B.git_state,
            require_plan: bool = True, log=print, tracked=None) -> dict:
    """A counted analysis needs git, the plan, and a build, training runs and analysis whose
    identities bind to each other; a reproduction runs without the plan and records that."""
    t0 = time.time()
    out = Path(out)
    existing = [n for n in OUTPUTS if (out / n).exists()]
    if existing:
        raise CheckFailed("outputs", f"{existing} already exist; remove them to rerun")
    if require_plan and not git:
        raise CheckFailed("commit", "a counted analysis needs git; a reproduction runs with "
                                    "--without-plan")
    state = git() if git else {"commit": None, "clean": None, "git": "not used"}
    if git:
        B.check_commit(state, "before the analysis")
    code = B.code_hashes(CODE_FILES)
    plan = B.plan_state()
    if require_plan and plan.get("plan") == "absent":
        raise CheckFailed("plan", "the plan is absent; a reproduction runs with --without-plan")
    runs_dir = Path(runs_dir)
    refs = {**D.REFERENCES, "screen_result": D.SCREEN} if refs is None else refs
    if set(refs) != set(REFERENCE_KEYS):
        raise CheckFailed("R12", f"references {sorted(refs)}, not {list(REFERENCE_KEYS)}")
    raw, audit_sha = B.read_once(runs_dir / "composite_audit.json")
    build = json.loads(raw)
    manifest_sha = B.sha256(runs_dir / "composites.sha256")
    inputs_sha = B.sha256(runs_dir / "inputs.sha256")
    if build.get("composites_sha256") != manifest_sha or build.get("inputs_sha256") != \
            inputs_sha or build.get("checks") != BUILD_CHECKS:
        raise CheckFailed("R12", "the build's audit doesn't match its manifests or its checks")
    if require_plan and build.get("plan") != plan:
        raise CheckFailed("R12", f"the build ran under plan {build.get('plan')}, not {plan}")
    build_code = build.get("code") or {}
    bad = B.code_record_problems(build_code, B.CODE_FILES, require_plan)
    if bad:
        raise CheckFailed("R12", [f"the build's code: {x}" for x in bad])
    rows, ref_hashes = B.references(design, {k: refs[k] for k in REFERENCE_KEYS[:3]})
    ref_hashes["screen_result"] = B.read_once(refs["screen_result"])[1]
    if build.get("references") != ref_hashes:
        raise CheckFailed("R12", "the reference tables aren't the bytes the build read: "
                                 f"{build.get('references')} against {ref_hashes}")
    if git:
        untracked = (tracked or B.untracked)(
            [runs_dir / n for n in ("composites.sha256", "inputs.sha256", "composite_audit.json")]
            + [runs_dir / f"{f}_s{s}.json" for f in D.FOLDS for s in D.SEEDS])
        if untracked:
            raise CheckFailed("commit", f"records not committed: {untracked}")
    frames = [(p.cube, d.isoformat()) for p in design.places for d in design.label_dates]
    runs = load_runs(runs_dir)
    run_facts = check_runs(runs, design, frames, manifest_sha, inputs_sha, require_plan)
    identity = {"composite_audit_sha256": audit_sha, "commit": build_code.get("commit"),
                "files": build_code.get("files"), "composites_sha256": manifest_sha,
                "inputs_sha256": inputs_sha}
    bad = [f"{f}_s{s}.json: the build it records isn't this one" for (f, s), r in runs.items()
           if r["record"].get("build") != identity]
    bad += same_code({"build": build_code["files"], "training": run_facts["code_files"],
                      "analysis": code})
    if bad:
        raise CheckFailed("R12", bad)
    info = quarter_info(build, design, rows)
    c = cells(runs, design, info)
    res = estimate(c, info, design)
    ex = expectations(res, list(design.classes))
    checks = {"R10": "passed", "R11": "passed", "R12": "passed"}
    tmp = out / f".writing-{os.getpid()}"
    tmp.mkdir(parents=True)
    try:
        write_csv(tmp / "cell_level.csv", cell_rows(c, info, design))
        write_csv(tmp / "fold_level.csv", res.fold_rows)
        (tmp / "analysis.txt").write_text(report(res, ex, design, checks))
        (tmp / "expectations.json").write_text(json.dumps({"expectations": ex}, indent=1) + "\n")
        if git:
            after = git()
            B.check_commit(after, "before writing")
            if after["commit"] != state["commit"]:
                raise CheckFailed("commit", "the code changed during the analysis")
        if B.code_hashes(CODE_FILES) != code:
            raise CheckFailed("commit", "the code files changed during the analysis")
        audit = {"plan": plan, "code": {**state, "files": code},
                 "commits": {"build": (build.get("code") or {}).get("commit"),
                             "training": run_facts["commit"], "analysis": state.get("commit")},
                 "launcher": run_facts["launcher"],
                 "software": B.versions(), "checks": checks,
                 "references": ref_hashes,
                 "composites_sha256": manifest_sha, "inputs_sha256": inputs_sha,
                 "composite_audit_sha256": audit_sha,
                 "runs": {f"{f}_s{s}.json": r["sha256"] for (f, s), r in runs.items()},
                 "gpu": run_facts["gpu"], "training_code": run_facts["code_files"],
                 "increments_largest_difference": res.increments_check,
                 "seconds": round(time.time() - t0, 1)}
        (tmp / "audit.json").write_text(json.dumps(audit, indent=1) + "\n")
        for n in OUTPUTS:
            os.replace(tmp / n, out / n)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"every check passed; {len(OUTPUTS)} files written")
    return {"results": res, "expectations": ex, "audit": audit}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--without-git", action="store_true")
    ap.add_argument("--without-plan", action="store_true",
                    help="a reproduction from a copy without the plan, recorded as such")
    a = ap.parse_args(argv)
    try:
        analyse(D.DESIGN, D.RUNS, D.RUNS, git=None if a.without_git else B.git_state,
                require_plan=not a.without_plan)
    except CheckFailed as e:
        print(f"stopped: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
