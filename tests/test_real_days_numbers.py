"""The numbers in the December 2026 post on real days and its METHOD.md that come from the
post's results, recomputed from the results files: cell_level.csv first, then checked against
fold_level.csv, seed_spread.json, expectations.json, coverage_by_class.csv, composite_audit.json
and figures.json.

IoU and its differences are written to three decimals, signed, with a minus sign (U+2212); shares
as whole percentages. Folds run NW, NE, SW, SE, and places Renshou, Fengcheng, Yangzhou, Andong.
"""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
POST = ROOT / "posts" / "2026-12-real-days"
RUNS = POST / "runs"
FOLDS = ["NW", "NE", "SW", "SE"]
PLACES = ["Renshou", "Fengcheng", "Yangzhou", "Andong"]
CLASSES = ["agriculture", "forest_veg", "impervious", "soil", "water"]
QUARTER = ["fold", "cube", "date", "quarter"]
MINUS = "\u2212"


def d3(x):
    return f"{x:+.3f}".replace("-", MINUS)


def pct(x):
    return f"{100 * x:.0f}%"


@pytest.fixture(scope="module")
def cells():
    return pd.read_csv(RUNS / "cell_level.csv")


@pytest.fixture(scope="module")
def folds():
    return pd.read_csv(RUNS / "fold_level.csv")


@pytest.fixture(scope="module")
def expectations():
    listed = json.loads((RUNS / "expectations.json").read_text())["expectations"]
    return {e["id"]: e for e in listed}


@pytest.fixture(scope="module")
def spread():
    rows = json.loads((RUNS / "seed_spread.json").read_text())["rows"]
    return {(r["contrast"], r["fold"]): r for r in rows}


def per_quarter(cells, a, b, measure, epoch, rows=None):
    """A - B within each test quarter, averaged over the three seeds."""
    d = cells[cells.epoch == epoch] if rows is None else cells[(cells.epoch == epoch) & rows]
    p = d.pivot_table(index=QUARTER + ["seed"], columns="arm", values=measure)
    q = (p[a] - p[b]).groupby(QUARTER).mean()
    assert (p.groupby(QUARTER).size() == 3).all()
    return q


def fold_values(cells, a, b, measure, epoch, rows=None):
    """The four fold values, quarters weighted equally within a fold, in the order of FOLDS."""
    return per_quarter(cells, a, b, measure, epoch, rows).groupby("fold").mean().loc[FOLDS]


def recorded(folds, contrast, measure, epoch, aggregation="quarter", subset="all"):
    f = folds[(folds.aggregation == aggregation) & (folds.set == subset)
              & (folds.epoch == epoch) & (folds.contrast == contrast) & (folds.measure == measure)]
    return f.set_index("fold").value.loc[FOLDS]


def checked(cells, folds, a, b, measure, epoch, rows=None, subset="all"):
    """Fold values from cell_level.csv, equal to fold_level.csv's within 1e-12."""
    v = fold_values(cells, a, b, measure, epoch, rows)
    r = recorded(folds, f"{a} - {b}", measure.replace("iou_", "iou:"), epoch, subset=subset)
    assert (v - r.values).abs().max() < 1e-12
    return v


def pooled(folds, contrast, measure):
    return recorded(folds, contrast, measure, 120, aggregation="pooled")


def test_the_files_are_the_ones_the_figures_read():
    record = json.loads((POST / "figures" / "figures.json").read_text())["inputs"]
    for name in ("cell_level.csv", "fold_level.csv", "analysis.txt", "seed_spread.json"):
        path = RUNS / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == \
            record[f"posts/2026-12-real-days/runs/{name}"]


def test_frames_quarters_and_statuses(cells):
    assert len(cells) == 4 * 3 * 84 * 4 * 4 == 16_128   # folds, seeds, quarters, models, epochs
    q = cells[(cells.epoch == 120) & (cells.arm == "baseline") & (cells.seed == 0)]
    assert len(q) == 336 and (q.groupby("fold").size() == 84).all()
    frames = q[["place", "date"]].drop_duplicates()
    assert len(frames) == 84 and (frames.groupby("place").size() == 21).all()
    assert (frames.date.min(), frames.date.max()) == ("2018-04-01", "2019-12-01")
    assert int((q.covered_all.astype(str).str.lower() == "true").sum()) == 269
    status = q.groupby("status").size()
    assert (status.fully_actual, status.entirely_filled, status.other) == (60, 211, 65)
    by_place = q.groupby(["status", "place"]).size().unstack().loc[:, PLACES]
    assert list(by_place.loc["fully_actual"]) == [8, 19, 13, 20]
    assert list(by_place.loc["entirely_filled"]) == [64, 55, 58, 34]
    assert list(by_place.loc["other"]) == [12, 10, 13, 30]
    by_fold = q.groupby(["status", "fold"]).size().unstack().loc[:, FOLDS]
    assert list(by_fold.loc["fully_actual"]) == [13, 17, 15, 15]
    assert list(by_fold.loc["entirely_filled"]) == [53, 53, 51, 54]
    assert list(by_fold.loc["other"]) == [18, 14, 18, 15]
    covered = q[q.covered_all.astype(str).str.lower() == "true"].groupby("fold").size()
    assert list(covered.loc[FOLDS]) == [69, 72, 57, 71]
    covered_place = q[q.covered_all.astype(str).str.lower() == "true"].groupby("place").size()
    assert list(covered_place.loc[PLACES]) == [50, 60, 79, 80]


def test_labelled_pixels_with_no_fully_actual_day():
    c = pd.read_csv(RUNS / "coverage_by_class.csv")
    totals = c.groupby("block")[["n_true", "n_not_covered"]].sum()
    assert (totals.n_true == 87_831_245).all()
    assert list(totals.n_not_covered.loc[["1-30", "31-60", "61-90"]]) == \
        [2_315_274, 1_526_802, 1_273_829]
    shares = totals.n_not_covered / totals.n_true
    assert [pct(shares[b]) for b in ("1-30", "31-60", "61-90")] == ["3%", "2%", "1%"]
    first = c[c.block == "1-30"].share_not_covered
    assert (pct(first.min()), pct(first.max())) == ("1%", "3%")
    path = RUNS / "composite_audit.json"
    analysis = json.loads((RUNS / "audit.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == analysis["composite_audit_sha256"]
    audit = json.loads(path.read_text())
    assert audit["totals"] == {"quarters": 336, "covered_all": 269, "fully_actual": 60,
                               "entirely_filled": 211, "other": 65}
    ranges = audit["range_totals"]
    assert all(v == 0 for part in ranges.values() for band in part.values() for v in band.values())


def test_history_against_the_baseline(cells, folds, expectations):
    h30 = checked(cells, folds, "h30", "baseline", "miou", 120)
    h60 = checked(cells, folds, "h60", "baseline", "miou", 120)
    h90 = checked(cells, folds, "h90", "baseline", "miou", 120)
    assert [d3(v.mean()) for v in (h30, h60, h90)] == ["+0.006", "+0.015", "+0.021"]
    assert all((v > 0).all() for v in (h30, h60, h90))
    assert [d3(x) for x in h90] == ["+0.011", "+0.028", "+0.022", "+0.024"]
    assert f"{h90.std():.3f}" == "0.007"
    assert (d3(h30.min()), d3(h30.max()), d3(h60.min()), d3(h60.max())) == \
        ("+0.005", "+0.009", "+0.002", "+0.020")
    assert int((h90 >= 0.020).sum()) == 3 and h90.idxmin() == "NW"
    ex1, ex2 = expectations["EX1"], expectations["EX2"]
    assert ex1["met"] and ex2["met"] and ex2["folds_holding"] == 3
    assert abs(ex2["values"]["h90 - baseline"] - h90.mean()) < 1e-12
    assert d3(ex2["values"]["h90 - baseline"]) == "+0.021"


def test_the_baseline_level(cells):
    """The post's scale for the gain: the baseline's and H90's mIoU at epoch 120, each quarter's
    three seeds averaged, quarters weighted equally within a fold, then the four folds' mean."""
    d = cells[cells.epoch == 120]
    level = d.groupby(QUARTER + ["arm"]).miou.mean().groupby(["fold", "arm"]).mean().unstack()
    level = level.loc[FOLDS]
    assert (f"{level.baseline.mean():.3f}", f"{level.h90.mean():.3f}") == ("0.464", "0.485")
    gain = fold_values(cells, "h90", "baseline", "miou", 120).mean()
    assert abs((level.h90 - level.baseline).mean() - gain) < 1e-12


def test_tables_md_worked_filter(folds):
    """TABLES.md's example: the primary's four fold rows in fold_level.csv and their mean."""
    r = recorded(folds, "h90 - baseline", "miou", 120)
    assert len(r) == 4 and f"{r.mean():.5f}" == "0.02127" and d3(r.mean()) == "+0.021"


@pytest.mark.skipif(not (POST / "TABLES.md").exists(), reason="TABLES.md is in the public tree")
def test_tables_md_names_each_tables_columns(cells, folds):
    """Every column a bullet of TABLES.md names, before its first colon, is in that table."""
    text = (POST / "TABLES.md").read_text(encoding="utf-8")
    for table, frame in (("cell_level.csv", cells), ("fold_level.csv", folds)):
        section = text.split(f"## `{table}`")[1].split("\n## ")[0]
        named = set()
        for line in section.splitlines():
            if line.startswith("- "):
                lead = line[2:].split(": ")[0]
                for name in re.findall(r"`([a-z_0-9<>]+)`", lead):
                    named |= {name.replace("<class>", c) for c in CLASSES} \
                        if "<class>" in name else {name}
        assert named and named <= set(frame.columns), (table, sorted(named - set(frame.columns)))


def test_the_sensitivities(cells, folds):
    by_epoch = [checked(cells, folds, "h90", "baseline", "miou", ep) for ep in (20, 40, 80)]
    assert [d3(v.mean()) for v in by_epoch] == ["+0.016", "+0.018", "+0.024"]
    assert all((v > 0).all() for v in by_epoch)
    assert f"{by_epoch[2].std():.3f}" == "0.001"
    rows = cells.covered_all.astype(str).str.lower() == "true"
    covered = checked(cells, folds, "h90", "baseline", "miou", 120, rows, "covered_all")
    assert (d3(covered.mean()), d3(covered.min()), d3(covered.max())) == \
        ("+0.022", "+0.014", "+0.030")
    p = pooled(folds, "h90 - baseline", "miou")
    assert d3(p.mean()) == "+0.018" and [d3(x) for x in p] == ["+0.009", "+0.018", "+0.022",
                                                               "+0.023"]


def test_the_increments(cells, folds, expectations, spread):
    parts = [checked(cells, folds, a, b, "miou", 120)
             for a, b in (("h30", "baseline"), ("h60", "h30"), ("h90", "h60"))]
    assert [d3(v.mean()) for v in parts] == ["+0.006", "+0.009", "+0.006"]
    assert [[d3(x) for x in v] for v in parts] == [
        ["+0.009", "+0.005", "+0.005", "+0.006"],
        ["+0.010", "+0.014", "+0.015", f"{MINUS}0.004"],
        [f"{MINUS}0.008", "+0.010", "+0.002", "+0.021"]]
    assert not ((parts[0] > parts[1]) & (parts[1] > parts[2])).any()
    assert expectations["EX3"]["folds_holding"] == 0 and not expectations["EX3"]["met"]
    assert all(v < 0 for v in spread[("h90 - h60", "NW")]["seeds"].values())
    for ep, want in ((20, ["+0.002", "+0.004", "+0.010"]), (40, ["+0.003", "+0.007", "+0.009"]),
                     (80, ["+0.005", "+0.005", "+0.014"])):
        got = [checked(cells, folds, a, b, "miou", ep).mean()
               for a, b in (("h30", "baseline"), ("h60", "h30"), ("h90", "h60"))]
        assert [d3(x) for x in got] == want
    rows = cells.covered_all.astype(str).str.lower() == "true"
    covered = [checked(cells, folds, a, b, "miou", 120, rows, "covered_all").mean()
               for a, b in (("h30", "baseline"), ("h60", "h30"), ("h90", "h60"))]
    assert [d3(x) for x in covered] == ["+0.007", "+0.009", "+0.006"]
    p = [pooled(folds, c, "miou").mean() for c in ("h30 - baseline", "h60 - h30", "h90 - h60")]
    assert [d3(x) for x in p] == ["+0.004", "+0.010", "+0.004"]


def test_by_class(cells, folds, expectations):
    v = {c: checked(cells, folds, "h90", "baseline", f"iou_{c}", 120) for c in CLASSES}
    for c in CLASSES:
        r = recorded(folds, "h90 - baseline", f"iou:{c}", 120)
        assert (v[c] - r.values).abs().max() < 1e-12 and (v[c] > 0).all()
    assert [d3(v[c].mean()) for c in CLASSES] == ["+0.038", "+0.019", "+0.009", "+0.014",
                                                   "+0.026"]
    assert [(d3(v[c].min()), d3(v[c].max())) for c in CLASSES] == [
        ("+0.004", "+0.065"), ("+0.009", "+0.029"), ("+0.002", "+0.016"),
        ("+0.009", "+0.021"), ("+0.022", "+0.031")]
    assert f"{v['agriculture'].std():.3f}" == "0.027"
    p = {c: pooled(folds, "h90 - baseline", f"iou:{c}") for c in CLASSES}
    assert [d3(p[c].mean()) for c in CLASSES] == ["+0.017", "+0.015", "+0.010", "+0.010",
                                                   "+0.038"]
    assert [d3(x) for x in p["agriculture"]] == [f"{MINUS}0.035", "+0.029", "+0.041", "+0.034"]
    assert [int((p[c] > 0).sum()) for c in CLASSES] == [3, 4, 4, 4, 4]   # the post leads with these
    rows = cells.covered_all.astype(str).str.lower() == "true"
    covered = [checked(cells, folds, "h90", "baseline", f"iou_{c}", 120, rows,
                       "covered_all").mean() for c in CLASSES]
    assert [d3(x) for x in covered] == ["+0.038", "+0.019", "+0.010", "+0.015", "+0.029"]
    ex4 = expectations["EX4"]
    assert not ex4["met"] and ex4["folds_holding"] == 2
    assert d3(ex4["values"]["iou:agriculture"]) == "+0.038"
    assert d3(ex4["values"]["iou:forest_veg"]) == "+0.019"
    assert ex4["values"]["iou:forest_veg"] < 0.020 <= ex4["values"]["iou:agriculture"]


def test_confusion_rates(cells):
    d = cells[cells.epoch == 120]

    def rate(arm, r):
        x = d[d.arm == arm].groupby(QUARTER)[f"rate_{r}"].mean().groupby("fold").mean()
        return x.loc[FOLDS]

    a2f, f2a = "agriculture_to_forest_veg", "forest_veg_to_agriculture"
    assert [pct(rate(a, a2f).mean()) for a in ("baseline", "h30", "h60", "h90")] == \
        ["32%", "31%", "30%", "30%"]
    assert [pct(rate(a, f2a).mean()) for a in ("baseline", "h30", "h60", "h90")] == \
        ["12%", "12%", "12%", "11%"]
    assert (pct(rate("baseline", a2f).min()), pct(rate("baseline", a2f).max())) == ("23%", "42%")
    assert (pct(rate("baseline", f2a).min()), pct(rate("baseline", f2a).max())) == ("7%", "15%")
    assert (rate("h90", a2f) < rate("baseline", a2f)).all()
    assert (rate("h90", f2a) < rate("baseline", f2a)).all()
    assert (d3((rate("h90", a2f) - rate("baseline", a2f)).mean()),
            d3((rate("h90", f2a) - rate("baseline", f2a)).mean())) == \
        (f"{MINUS}0.019", f"{MINUS}0.011")


def test_by_label_date_status(cells, folds):
    want = {"h90 - baseline": ["+0.021", "+0.021", "+0.023"],
            "h60 - baseline": ["+0.013", "+0.015", "+0.018"],
            "h30 - baseline": ["+0.005", "+0.005", "+0.010"]}
    for contrast, values in want.items():
        a, b = contrast.split(" - ")
        q = per_quarter(cells, a, b, "miou", 120)
        status = cells[(cells.epoch == 120) & (cells.arm == "baseline") & (cells.seed == 0)]
        status = status.set_index(QUARTER).status
        got = q.groupby(status.loc[q.index].values).mean()
        assert [d3(got[s]) for s in ("fully_actual", "entirely_filled", "other")] == values
        for s in ("fully_actual", "entirely_filled", "other"):
            r = folds[(folds.aggregation == f"status:{s}") & (folds.contrast == contrast)
                      & (folds.measure == "miou")].value
            assert len(r) == 1 and abs(float(r.iloc[0]) - got[s]) < 1e-12


def test_the_seed_spread(cells, spread):
    d = cells[cells.epoch == 120].pivot_table(index=QUARTER + ["seed"], columns="arm",
                                               values="miou")
    by_seed = (d.h90 - d.baseline).groupby(["fold", "seed"]).mean().unstack().loc[FOLDS]
    want = {"NW": ["+0.022", f"{MINUS}0.010", "+0.022"],
            "NE": ["+0.011", "+0.046", "+0.027"],
            "SW": ["+0.023", "+0.021", "+0.022"],
            "SE": ["+0.028", "+0.021", "+0.022"]}
    for f in FOLDS:
        assert [d3(x) for x in by_seed.loc[f]] == want[f]
        r = spread[("h90 - baseline", f)]
        assert max(abs(r["seeds"][str(s)] - by_seed.loc[f, s]) for s in (0, 1, 2)) < 1e-12
    sd = by_seed.std(axis=1)
    assert [f"{x:.3f}" for x in sd] == ["0.018", "0.018", "0.001", "0.004"]
    assert d3(by_seed.loc["NW", 1]) == f"{MINUS}0.010"
    positive = {c: sum(v > 0 for f in FOLDS for v in spread[(c, f)]["seeds"].values())
                for c in ("h30 - baseline", "h60 - baseline", "h90 - baseline", "h60 - h30",
                          "h90 - h60")}
    assert list(positive.values()) == [11, 11, 11, 10, 8]


def test_figure_1():
    printed = json.loads((POST / "figures" / "figures.json").read_text())
    assert printed["printed"]["frame"] == "Renshou, 2019-12-01"
    assert [printed["printed"][f"covered:block_{b}"] for b in ("1_30", "31_60", "61_90")] == \
        ["24%", "100%", "100%"]
    assert printed["printed"]["status"] == "entirely filled in all four quarters"
    assert printed["frame"]["pixels_not_covered"] == {"block_1_30": 793_099, "block_31_60": 0,
                                                      "block_61_90": 0}
