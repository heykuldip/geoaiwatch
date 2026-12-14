"""The numbers in the December 2026 post on pixels and colors and its METHOD.md that come from
the post's results, recomputed from the results files: cell_level.csv first, then checked against
fold_level.csv, expectations.json, boundary.csv, offsets.csv, build_audit.json, the run records
and figures.json.

IoU and its differences are written to three decimals, signed, with a minus sign (U+2212), and
with the digits a value needs where three would put it on the other side of 0.020; shares as
whole percentages, one decimal below 1%. Folds run NW, NE, SW, SE, and places Renshou, Fengcheng,
Yangzhou, Andong.
"""
import hashlib
import json
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
POST = ROOT / "posts" / "2026-12-pixels-or-colors"
RUNS = POST / "runs"
FOLDS = ["NW", "NE", "SW", "SE"]
CUBES = {"6466_3380_13": "Renshou", "6730_3430_13": "Fengcheng", "6813_3313_13": "Yangzhou",
         "7026_3201_13": "Andong"}
CLASSES = ["agriculture", "forest_veg", "impervious", "soil", "water"]
QUARTER = ["fold", "cube", "date", "quarter"]
MINUS = "−"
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
pytestmark = pytest.mark.skipif(not (RUNS / "cell_level.csv").exists(),
                                reason="the post's results aren't in this copy")


def d3(x):
    """Three decimals, more where three would cross 0.020 or 0, with a true minus sign."""
    x = float(x)

    def side(v):
        return (v > 0) - (v < 0), (abs(v) > 0.02) - (abs(v) < 0.02)
    for n in range(3, 8):
        s = f"{x:+.{n}f}"
        if side(float(s)) == side(x):
            return s.replace("-", MINUS)
    raise AssertionError(x)


def pct(n, d):
    x = 100 * n / d
    return f"{x:.1f}%" if x < 1 else f"{x:.0f}%"


@pytest.fixture(scope="module")
def cells():
    return pd.read_csv(RUNS / "cell_level.csv")


@pytest.fixture(scope="module")
def folds():
    return pd.read_csv(RUNS / "fold_level.csv")


@pytest.fixture(scope="module")
def expectations():
    return {e["id"]: e for e in json.loads((RUNS / "expectations.json").read_text())
            ["expectations"]}


def per_quarter(cells, name, measure="miou", epoch=120, rows=None):
    """The contrast within each test quarter and seed, averaged over the three seeds."""
    d = cells[cells.epoch == epoch] if rows is None else cells[(cells.epoch == epoch) & rows]
    p = d.pivot_table(index=QUARTER + ["seed"], columns="arm", values=measure)
    assert (p.groupby(QUARTER).size() == 3).all()
    v = sum(w * p[a] for a, w in CONTRASTS[name].items())
    return v.groupby(QUARTER).mean()


def fold_values(cells, name, measure="miou", epoch=120, rows=None):
    return per_quarter(cells, name, measure, epoch, rows).groupby("fold").mean().loc[FOLDS]


def recorded(folds, name, measure="miou", epoch=120, method="per quarter", subset="all"):
    r = folds[(folds.set == subset) & (folds.method == method) & (folds.epoch == epoch)
              & (folds.contrast == name) & (folds.measure == measure)]
    assert len(r) == 1
    return r.iloc[0]


def checked(cells, folds, name, measure="miou", epoch=120, rows=None, subset="all"):
    """Fold values from cell_level.csv, equal to fold_level.csv's within 1e-12."""
    v = fold_values(cells, name, measure, epoch, rows)
    r = recorded(folds, name, measure.replace("iou_", "iou:"), epoch, subset=subset)
    assert max(abs(v[f] - float(r[f])) for f in FOLDS) < 1e-12
    return v


def test_the_files_are_the_ones_the_figures_read():
    record = json.loads((POST / "figures" / "figures.json").read_text())["inputs"]
    for name in ("cell_level.csv", "fold_level.csv", "analysis.txt", "build_audit.json"):
        assert hashlib.sha256((RUNS / name).read_bytes()).hexdigest() == \
            record[f"posts/2026-12-pixels-or-colors/runs/{name}"]


def test_frames_quarters_and_runs(cells):
    assert len(cells) == 4 * 3 * 96 * 6 * 4 == 27_648      # folds, seeds, quarters, arms, epochs
    q = cells[(cells.epoch == 120) & (cells.arm == "F3") & (cells.seed == 0)]
    assert len(q) == 384 and (q.groupby("fold").size() == 96).all()
    frames = q[["cube", "date"]].drop_duplicates()
    assert len(frames) == 96 and (frames.groupby("cube").size() == 24).all()
    assert (frames.date.min(), frames.date.max()) == ("2018-01-01", "2019-12-01")


HEADLINES = {   # value, folds positive, smallest fold, largest fold
    "primary": ("+0.005", 4, "+0.001", "+0.009"),
    "pixels": ("+0.014", 4, "+0.009", "+0.019"),
    "pixels with S4": ("+0.008", 4, "+0.002", "+0.011"),
    "pixels with S10": ("+0.007", 4, "+0.003", "+0.011"),
    "colors at 3 m": ("+0.012", 4, "+0.004", "+0.019"),
    "colors at 10 m": ("+0.013", 4, "+0.010", "+0.0197"),
    "colors by pixel size": (MINUS + "0.001", 2, MINUS + "0.008", "+0.009"),
    "the composite's four at 3 m": ("+0.011", 3, MINUS + "0.004", "+0.021"),
    "the composite's four at 10 m": ("+0.017", 4, "+0.014", "+0.022"),
    "the four bands by pixel size": ("+0.006", 4, "+0.001", "+0.018"),
}


@pytest.mark.parametrize("name", list(HEADLINES))
def test_each_contrast_at_epoch_120(cells, folds, name):
    v = checked(cells, folds, name)
    value, positive, lo, hi = HEADLINES[name]
    assert d3(v.mean()) == value and int((v > 0).sum()) == positive
    assert (d3(v.min()), d3(v.max())) == (lo, hi)


def test_the_trade_is_an_identity(cells):
    a = per_quarter(cells, "primary")
    b = per_quarter(cells, "colors at 10 m") - per_quarter(cells, "pixels with S4")
    assert (a - b).abs().max() < 1e-12


def test_each_arm_for_scale(cells):
    d = cells[cells.epoch == 120].groupby(QUARTER + ["arm"]).miou.mean()
    by_fold = d.groupby(["fold", "arm"]).mean().unstack()
    want = {"F3": "0.463", "F10": "0.449", "F3+S4": "0.474", "F10+S4": "0.466",
            "F3+S10": "0.485", "F10+S10": "0.479"}
    assert {a: f"{by_fold[a].mean():.3f}" for a in want} == want


def test_the_sensitivities_of_the_trade(cells, folds):
    want = {20: ("primary", MINUS + "0.001", 1), 40: ("primary", "+0.004", 1),
            80: ("primary", "+0.002", 1)}
    for ep, (name, value, negative) in want.items():
        v = checked(cells, folds, name, epoch=ep)
        assert d3(v.mean()) == value and int((v < 0).sum()) == negative
    over = {"colors at 10 m": ["+0.013", "+0.011", "+0.011"],
            "pixels with S4": ["+0.014", "+0.007", "+0.009"]}
    for name, values in over.items():
        assert [d3(checked(cells, folds, name, epoch=e).mean()) for e in (20, 40, 80)] == values
    pooled = recorded(folds, "primary", method="pooled")
    assert d3(float(pooled["mean"])) == "+0.005" and int(pooled.n_positive) == 2
    covered = cells.covered_30.astype(str).str.lower() == "true"
    q = cells[covered & (cells.epoch == 120) & (cells.arm == "F3") & (cells.seed == 0)]
    assert len(q) == 156 and q.groupby("fold").size().loc[FOLDS].tolist() == [35, 40, 33, 48]
    v = checked(cells, folds, "primary", rows=covered, subset="covered_30")
    assert d3(v.mean()) == "+0.004" and int((v > 0).sum()) == 4


CLASS_VALUES = {
    "pixels": {"agriculture": "+0.018", "impervious": "+0.033"},
    "colors at 3 m": {"agriculture": "+0.025"},
    "colors at 10 m": {"agriculture": "+0.035"},
    "the composite's four at 3 m": {"water": "+0.037"},
    "the composite's four at 10 m": {"water": "+0.035"},
    "primary": {"agriculture": "+0.028", "impervious": MINUS + "0.011"},
}


@pytest.mark.parametrize("name", list(CLASS_VALUES))
def test_land_types(cells, folds, name):
    for c, value in CLASS_VALUES[name].items():
        assert d3(checked(cells, folds, name, f"iou_{c}").mean()) == value


def test_the_trade_on_boundary_and_interior_pixels(folds):
    got = [d3(float(recorded(folds, "primary", m)["mean"]))
           for m in ("share_boundary", "share_interior", "regional")]
    assert got == [MINUS + "0.002", "+0.010", MINUS + "0.012"]


def test_the_expectations(expectations):
    holding = {e: [p["folds_holding"] for p in expectations[e]["parts"]]
               for e in ("EX1", "EX2", "EX3", "EX4")}
    assert holding == {"EX1": [4, 2, 3], "EX2": [4], "EX3": [4, 4, 4, 3], "EX4": [2]}
    assert all(e["status"] == "met" for e in expectations.values())
    assert all(p["practical"] is False for e in expectations.values() for p in e["parts"])


def test_the_halves_follow_the_places(cells):
    b = pd.read_csv(RUNS / "boundary.csv")
    for f in ("NW", "NE"):
        h = b[b.quarter == f].groupby(["cube", "half"]).size().unstack(fill_value=0)
        assert h.loc["6466_3380_13", "more"] == h.loc["6813_3313_13", "more"] == 24
        assert h.loc["6730_3430_13", "other"] == h.loc["7026_3201_13", "other"] == 24
    q = per_quarter(cells, "pixels").reset_index()
    half = cells[(cells.epoch == 120) & (cells.arm == "F3") & (cells.seed == 0)][
        QUARTER + ["half"]]
    q = q.merge(half, on=QUARTER)
    feng = q[(q.cube == "6730_3430_13")]
    assert set(feng.half) == {"other"} and len(feng) == 96
    v = feng[0].mean()
    assert v > 0.02 and f"{v:+.4f}" == "+0.0205"


def test_windows_and_boundary_shares(cells):
    q = cells[(cells.epoch == 120) & (cells.arm == "F3") & (cells.seed == 0)]
    w = [int(q[f"labelled_window_{n}"].sum()) for n in ("30", "60", "90", "none")]
    assert w == [93_085_674, 6_729_471, 488_712, 64_847] and sum(w) == 100_368_704
    assert [pct(n, sum(w)) for n in w[:3]] == ["93%", "7%", "0.5%"]
    b = pd.read_csv(RUNS / "boundary.csv").groupby("cube").sum(numeric_only=True)
    imp = (b.boundary_impervious / (b.boundary_impervious + b.interior_impervious)).round(3)
    assert imp.to_dict() == {"6466_3380_13": 0.930, "6730_3430_13": 0.820,
                             "6813_3313_13": 0.856, "7026_3201_13": 0.792}


def test_the_offset():
    o = pd.read_csv(RUNS / "offsets.csv")
    o = o[o.summary == "place"].set_index("cube")
    north = {CUBES[c]: json.loads(o.north_m[c])[0] for c in CUBES}
    east = {CUBES[c]: json.loads(o.east_m[c])[0] for c in CUBES}
    assert north == pytest.approx({"Renshou": 1.4, "Fengcheng": 5.45, "Yangzhou": 7.25,
                                   "Andong": 3.05})
    assert east == pytest.approx({"Renshou": -0.8, "Fengcheng": -1.75, "Yangzhou": -1.85,
                                  "Andong": -2.85})
    assert o.frames.astype(int).to_dict() == {"6466_3380_13": 21, "6730_3430_13": 14,
                                              "6813_3313_13": 22, "7026_3201_13": 12}


def test_the_build_audit():
    a = json.loads((RUNS / "build_audit.json").read_text())
    dn0 = a["dn0_views_left_out_and_pixels_with_none"]
    assert sum(v[0] for v in dn0.values()) == 2_101
    assert {k: v[1] for k, v in dn0.items() if v[1]} == {"7026_3201_13 B02": 72,
                                                        "7026_3201_13 B08": 45}
    s2 = a["range_counts"]["sentinel2_below_0_above_1_views"]
    assert pct(*s2["7026_3201_13 B02"][0::2]) == "0.6%"
    assert pct(*s2["6813_3313_13 B02"][0::2]) == "0.4%"
    assert pct(s2["7026_3201_13 B08"][1], s2["7026_3201_13 B08"][2]) == "0.1%"
    assert a["range_counts"]["pf_sr_below_1_above_10000"] == [[0, 0]] * 4


def test_the_runs_and_figure_1():
    seconds = [json.loads((RUNS / f"{f}_s{s}.json").read_text())["seconds"]
               for f in FOLDS for s in (0, 1, 2)]
    assert f"{sum(seconds) / 3600:.2f}" == "9.09"
    frame = json.loads((POST / "figures" / "figures.json").read_text())["frame"]
    assert (frame["pixels_from_30_days"], frame["pixels"]) == (258_487, 262_144)
    assert pct(frame["pixels_from_30_days"], frame["pixels"]) == "99%"
