"""The real-days post's within-fold seed spread: against a separate computation with numpy, and
stopping, with nothing written, on a missing, repeated or disagreeing input."""
from __future__ import annotations

import csv
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "posts" / "2026-12-real-days" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
S = importlib.import_module("real_days_seed_spread")
D = importlib.import_module("real_days_design")

QUARTERS = (("6466_3380_13", "2018-04-01"), ("7026_3201_13", "2019-12-01"))
CELL_FIELDS = ["fold", "seed", "cube", "date", "quarter", "arm", "epoch", "miou"]
FOLD_FIELDS = ["aggregation", "set", "epoch", "contrast", "measure", "fold", "n_quarters", "value"]


def world(tmp_path, seed=7):
    """Cell rows at epochs 80 and 120, and fold values computed as the analysis computes them:
    within each quarter over seeds, then over quarters."""
    rng = np.random.default_rng(seed)
    miou = {(f, s, c, d, a, e): float(rng.uniform(0.3, 0.8))
            for f in S.FOLDS for s in S.SEEDS for c, d in QUARTERS for a in S.ARMS
            for e in (80, 120)}
    cells = [{"fold": f, "seed": s, "cube": c, "date": d, "quarter": f, "arm": a, "epoch": e,
              "miou": repr(v)} for (f, s, c, d, a, e), v in miou.items()]
    folds = []
    for a, b in S.CONTRASTS:
        for f in S.FOLDS:
            q = [np.mean([miou[(f, s, c, d, a, 120)] - miou[(f, s, c, d, b, 120)]
                          for s in S.SEEDS]) for c, d in QUARTERS]
            folds.append({"aggregation": "quarter", "set": "all", "epoch": 120,
                          "contrast": f"{a} - {b}", "measure": "miou", "fold": f,
                          "n_quarters": len(QUARTERS), "value": repr(float(np.mean(q)))})
            folds.append({**folds[-1], "set": "covered_all", "value": "0.5"})
    return tmp_path, miou, cells, folds


def write(folder: Path, cells, folds):
    for name, fields, rows in (("cell_level.csv", CELL_FIELDS, cells),
                               ("fold_level.csv", FOLD_FIELDS, folds)):
        with open(folder / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def run(folder):
    return S.run(folder, use_git=False, log=lambda *_: None, n_quarters=len(QUARTERS))


def test_constants_are_the_design():
    assert S.FOLDS == D.FOLDS and S.SEEDS == D.SEEDS and S.EPOCH == D.PRIMARY_EPOCH
    assert S.ARMS == tuple(a for a, _ in D.ARMS)
    assert S.QUARTERS_PER_FOLD == D.DESIGN.n_quarters // len(D.FOLDS)


def test_spread_against_numpy(tmp_path):
    folder, miou, cells, folds = world(tmp_path)
    write(folder, cells, folds)
    rec = run(folder)
    assert rec["code"]["git"] == "not used" and rec["largest_difference_from_fold_level"] <= 1e-12
    assert len(rec["rows"]) == len(S.CONTRASTS) * len(S.FOLDS)
    for r in rec["rows"]:
        a, b = r["contrast"].split(" - ")
        v = np.array([np.mean([miou[(r["fold"], s, c, d, a, 120)]
                               - miou[(r["fold"], s, c, d, b, 120)] for c, d in QUARTERS])
                      for s in S.SEEDS])
        assert np.allclose([r["seeds"][str(s)] for s in S.SEEDS], v, rtol=0, atol=1e-15)
        assert abs(r["sd"] - v.std(ddof=1)) < 1e-15
    assert json.loads((folder / S.OUTPUT).read_text())["rows"] == rec["rows"]


def test_other_epochs_are_ignored(tmp_path):
    folder, _, cells, folds = world(tmp_path)
    cells = [{**c, "miou": "9.0"} if c["epoch"] == 80 else c for c in cells]
    write(folder, cells, folds)
    run(folder)


@pytest.mark.parametrize("broken", ["missing", "repeated", "fold_level", "quarter", "extra"])
def test_stops_with_nothing_written(tmp_path, broken):
    folder, _, cells, folds = world(tmp_path)
    at120 = [i for i, c in enumerate(cells) if c["epoch"] == 120]
    if broken == "missing":
        del cells[at120[5]]
    elif broken == "repeated":
        cells.append(dict(cells[at120[5]]))
    elif broken == "fold_level":
        r = folds[2]
        r["value"] = repr(float(r["value"]) + 1e-9)
    elif broken == "quarter":
        cells[at120[5]]["quarter"] = "SE" if cells[at120[5]]["fold"] != "SE" else "NW"
    elif broken == "extra":
        cells.append({**cells[at120[5]], "arm": "h120"})
    write(folder, cells, folds)
    with pytest.raises(S.CheckFailed):
        run(folder)
    assert not (folder / S.OUTPUT).exists()


def test_existing_output_is_refused(tmp_path):
    folder, _, cells, folds = world(tmp_path)
    write(folder, cells, folds)
    (folder / S.OUTPUT).write_text("{}")
    with pytest.raises(S.CheckFailed):
        run(folder)
    assert (folder / S.OUTPUT).read_text() == "{}"
