"""The spread of the real-days post's mIoU contrasts across seeds within each fold.

    python posts/2026-12-real-days/scripts/real_days_seed_spread.py

A description computed after the results, from the committed cell_level.csv. For each contrast,
fold and seed at epoch 120: the mean over the fold's test quarters of that seed's contrast; then,
per fold, the standard deviation of the three seeds' values (divisor n - 1), as the near-infrared
post computed its within-fold seed spread. The mean of each fold's three values is checked
against fold_level.csv. Nothing is written unless every check passes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

POST = Path(__file__).resolve().parents[1]
REPO = POST.parents[1]
RUNS = POST / "runs"
FOLDS = ("NW", "NE", "SW", "SE")
SEEDS = (0, 1, 2)
ARMS = ("baseline", "h30", "h60", "h90")
CONTRASTS = (("h30", "baseline"), ("h60", "baseline"), ("h90", "baseline"), ("h60", "h30"),
             ("h90", "h60"))
EPOCH = 120
QUARTERS_PER_FOLD = 84
TOLERANCE = 1e-12
OUTPUT = "seed_spread.json"


class CheckFailed(Exception):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_cells(path: Path) -> dict:
    """mIoU per fold, seed, place, date and arm at the epoch, each key once."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["epoch"]) != EPOCH:
                continue
            if r["quarter"] != r["fold"]:
                raise CheckFailed(f"{r['fold']} {r['cube']} {r['date']}: quarter {r['quarter']}")
            key = (r["fold"], int(r["seed"]), r["cube"], r["date"], r["arm"])
            if key in out:
                raise CheckFailed(f"{key}: repeated")
            out[key] = float(r["miou"])
    return out


def read_fold_values(path: Path) -> dict:
    """The analysis's fold values of each mIoU contrast at the epoch, over all test quarters."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if (r["aggregation"], r["set"], r["measure"]) == ("quarter", "all", "miou") and \
                    int(r["epoch"]) == EPOCH and " - " in r["contrast"]:
                out[(r["contrast"], r["fold"])] = float(r["value"])
    return out


def spread(cells: dict, fold_values: dict, n_quarters: int = QUARTERS_PER_FOLD) -> tuple:
    quarters = {f: sorted({(k[2], k[3]) for k in cells if k[0] == f}) for f in FOLDS}
    bad = [f"{f}: {len(q)} quarters, not {n_quarters}" for f, q in quarters.items()
           if len(q) != n_quarters]
    want = {(f, s, c, d, a) for f in FOLDS for s in SEEDS for c, d in quarters[f] for a in ARMS}
    bad += [f"{k}: missing" for k in sorted(want - set(cells))[:20]]
    bad += [f"{k}: not a key of the design" for k in sorted(set(cells) - want)[:20]]
    if bad:
        raise CheckFailed(bad)
    rows, worst = [], 0.0
    for a, b in CONTRASTS:
        name = f"{a} - {b}"
        for f in FOLDS:
            v = [sum(cells[(f, s, c, d, a)] - cells[(f, s, c, d, b)] for c, d in quarters[f])
                 / len(quarters[f]) for s in SEEDS]
            mean = sum(v) / len(v)
            ref = fold_values.get((name, f))
            if ref is None:
                raise CheckFailed(f"{name} {f}: not in fold_level.csv")
            worst = max(worst, abs(mean - ref))
            rows.append({"contrast": name, "fold": f, "seeds": dict(zip(map(str, SEEDS), v)),
                         "mean": mean, "fold_level": ref, "sd": statistics.stdev(v)})
    if worst > TOLERANCE:
        raise CheckFailed(f"the seeds' means differ from fold_level.csv by {worst}")
    return rows, worst


def git_state() -> dict:
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                          text=True)
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain",
                            "--untracked-files=no"], capture_output=True, text=True)
    if head.returncode or dirty.returncode:
        return {"commit": None, "clean": None}
    return {"commit": head.stdout.strip(), "clean": dirty.stdout.strip() == ""}


def tracked(paths) -> list:
    return [Path(p).name for p in paths if subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "--error-unmatch", "--", str(Path(p).resolve())],
        capture_output=True).returncode]


def run(runs: Path, use_git: bool = True, log=print, n_quarters: int = QUARTERS_PER_FOLD) -> dict:
    runs = Path(runs)
    inputs = [runs / "cell_level.csv", runs / "fold_level.csv", Path(__file__)]
    if (runs / OUTPUT).exists():
        raise CheckFailed(f"{OUTPUT} already exists; remove it to rerun")
    state = {"commit": None, "clean": None, "git": "not used"}
    if use_git:
        state = git_state()
        if not state["commit"] or state["clean"] is not True:
            raise CheckFailed(f"not a clean git checkout: {state}")
        missing = tracked(inputs)
        if missing:
            raise CheckFailed(f"not committed: {missing}")
    hashes = {p.name: sha256(p) for p in inputs}
    rows, worst = spread(read_cells(inputs[0]), read_fold_values(inputs[1]), n_quarters)
    if {p.name: sha256(p) for p in inputs} != hashes or (use_git and git_state() != state):
        raise CheckFailed("the inputs or the checkout changed during the run")
    record = {"description": "within-fold spread of the mIoU contrasts across seeds 0, 1 and 2, "
                             "computed after the results; descriptive",
              "epoch": EPOCH, "code": state, "inputs": hashes,
              "largest_difference_from_fold_level": worst, "rows": rows}
    (runs / OUTPUT).write_text(json.dumps(record, indent=1) + "\n")
    log(f"{'contrast':<16}{'fold':<6}{'seed 0':>9}{'seed 1':>9}{'seed 2':>9}{'mean':>9}{'sd':>8}")
    for r in rows:
        s = r["seeds"]
        log(f"{r['contrast']:<16}{r['fold']:<6}{s['0']:>+9.4f}{s['1']:>+9.4f}{s['2']:>+9.4f}"
            f"{r['mean']:>+9.4f}{r['sd']:>8.4f}")
    log(f"largest difference from fold_level.csv {worst:.1e}; {OUTPUT} written")
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--without-git", action="store_true")
    a = ap.parse_args(argv)
    try:
        run(RUNS, use_git=not a.without_git)
    except CheckFailed as e:
        print(f"stopped: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
