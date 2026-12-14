"""Post 4's figures: drawn from synthetic tables at the design's size and one small synthetic frame,
the tables' fold values and report computed here, and stopping, with nothing written, on an input
broken so that every other compared quantity stays equal."""
from __future__ import annotations

import csv
import hashlib
import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "posts" / "2026-12-pixels-or-colors" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
G = importlib.import_module("pixels_or_colors_figures")
D = G.D

CLASSES = list(D.CLASSES)
LEVEL = {"F3": 0.46, "F10": 0.45, "F3+S4": 0.47, "F10+S4": 0.465, "F3+S10": 0.485,
         "F10+S10": 0.478}
CUBE, DAY, QUARTER = G.FRAME
HALF = 8
ITEMS = ["S2A_MSIL2A_20180305T024541_N0500_R132_T50SPA_20230612T101010",
         "S2B_MSIL2A_20180320T024539_N0500_R132_T50SPA_20230612T111111"]


def quarters():
    return [(p.cube, d.isoformat()) for p in D.PLACES for d in D.MAP_DATES]


def make_cells(seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for f in D.FOLDS:
        for s in D.SEEDS:
            for c, d in quarters():
                for e in D.EVALUATION_EPOCHS:
                    for a in G.ARMS:
                        iou = {k: float(LEVEL[a] + rng.normal(0, 0.03)) for k in CLASSES}
                        rows.append({"fold": f, "seed": s, "cube": c, "date": d, "quarter": f,
                                     "arm": a, "epoch": e,
                                     "miou": repr(sum(iou.values()) / len(iou)),
                                     **{f"iou_{k}": repr(v) for k, v in iou.items()}})
    return rows


def reference(rows):
    """Fold values by a second route: per quarter over seeds with numpy, then over quarters."""
    by = {}
    for r in rows:
        by[(r["fold"], r["seed"], r["cube"], r["date"], r["arm"], r["epoch"])] = r
    out = {}
    for e in D.EVALUATION_EPOCHS:
        for n, combo in G.CONTRASTS.items():
            for m in G.MEASURES if e == D.PRIMARY_EPOCH else ("miou",):
                col = "miou" if m == "miou" else f"iou_{m.split(':')[1]}"
                folds = {}
                for f in D.FOLDS:
                    q = np.array([[sum(w * float(by[(f, s, c, d, a, e)][col])
                                       for a, w in combo.items()) for s in D.SEEDS]
                                  for c, d in quarters()])
                    folds[f] = float(q.mean(axis=1).mean())
                out[(e, n, m)] = {"folds": folds, "mean": sum(folds.values()) / 4}
    return out


def write_tables(runs: Path, rows, ref):
    with open(runs / "cell_level.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fields = ["set", "method", "epoch", "contrast", "measure", *D.FOLDS, "mean"]
    with open(runs / "fold_level.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for (e, n, m), v in ref.items():
            w.writerow({"set": "all", "method": "per quarter", "epoch": e, "contrast": n,
                        "measure": m, **{f: repr(v["folds"][f]) for f in D.FOLDS},
                        "mean": repr(v["mean"])})
            w.writerow({"set": "all", "method": "pooled", "epoch": e, "contrast": n,
                        "measure": m, **{f: "0.5" for f in D.FOLDS}, "mean": "0.5"})
    ep = D.PRIMARY_EPOCH
    lines = ["Post 4: R12 passed", "", "Epoch 120, all 384 test quarters, ΔmIoU:"]
    lines += [f"  {n}: {G.fmt(ref[(ep, n, 'miou')]['mean'])} (folds ...)" for n in G.CONTRASTS]
    lines += ["Each arm's mIoU, for scale:", "  arm F3: +0.460 (folds ...)",
              "Per-class ΔIoU (mean of the four folds):"]
    lines += [f"  {n}: " + ", ".join(f"{c} {G.fmt(ref[(ep, n, f'iou:{c}')]['mean'])}"
                                     for c in CLASSES) for n in G.CONTRASTS]
    lines += ["Regional gain (boundary share's contrast less the interior share's):",
              "  primary: +0.300; boundary +0.1", "",
              "Sensitivities, the primary, colors at 10 m and pixels with S4:"]
    for e in D.EVALUATION_EPOCHS[:-1]:
        lines.append(f" all, per quarter, epoch {e}, quarters by fold {{}}:")
        lines += [f"  {n}: {G.fmt(ref[(e, n, 'miou')]['mean'])} (folds ...)"
                  for n in G.OVER_TRAINING]
        lines.append(f" all, pooled, epoch {e}, quarters by fold {{}}:")
        lines += [f"  {n}: +0.900 (folds ...)" for n in G.OVER_TRAINING]
    lines += ["", "Descriptive:", "  The halves: primary: +0.7"]
    (runs / "analysis.txt").write_text("\n".join(lines) + "\n")


def write_frame(store: Path, runs: Path, n30: int, used=ITEMS):
    rng = np.random.default_rng(1)
    t = 2 * HALF
    window = np.full((t, t), 60, np.uint8)
    flat = window[:HALF, :HALF].copy().reshape(-1)
    flat[:n30] = 30
    window[:HALF, :HALF] = flat.reshape(HALF, HALF)
    arrays = {"sr": rng.integers(1, 3000, (4, t, t)).astype(np.uint16),
              "averaged": rng.random((4, t, t)).astype(np.float32) * 0.3,
              "composite": rng.random((10, t, t)).astype(np.float32) * 0.4,
              "mask": np.ones((t, t), np.uint8), "window": window,
              "views": np.ones((t, t), np.uint8), "boundary": np.zeros((t, t), np.uint8),
              "label": np.zeros((t, t), np.uint8)}
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    rel = f"frames/{CUBE}_{DAY}.npz"
    (store / "frames").mkdir(parents=True, exist_ok=True)
    (store / rel).write_bytes(buf.getvalue())
    sha = hashlib.sha256(buf.getvalue()).hexdigest()
    (runs / "frames.sha256").write_text(f"{'0' * 64}  frames/other.npz\n{sha}  {rel}\n")
    (runs / "build_audit.json").write_text(json.dumps(
        {"frames": {f"{CUBE} {DAY}": {"used": list(used)}}}))


def write_windows(path: Path, n30: int, n: int = HALF * HALF):
    fields = ["cube", "place", "map_date", "window_days", "quarter", "acquisitions", "n_pixels",
              "n_clear_strict"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for q in D.FOLDS:
            for days in (30, 60):
                w.writerow({"cube": CUBE, "place": "Yangzhou", "map_date": DAY,
                            "window_days": days, "quarter": q, "acquisitions": 2,
                            "n_pixels": n, "n_clear_strict": n30 if days == 30 else n})


@pytest.fixture(scope="module")
def tables():
    rows = make_cells()
    return rows, reference(rows)


def world(tmp_path, tables, n30=63):
    rows, ref = tables
    runs, store = tmp_path / "runs", tmp_path / "store"
    runs.mkdir()
    write_tables(runs, rows, ref)
    write_frame(store, runs, n30)
    write_windows(tmp_path / "windows.csv", n30)
    ep = D.PRIMARY_EPOCH
    captions = {n: G.fmt(ref[(ep, n, "miou")]["mean"]) for n in G.CONTRASTS}
    captions.update(threshold="+0.020", frame="Yangzhou, 2018-04-01, NW quarter",
                    covered_30=G.pct(n30, HALF * HALF), year="2018")
    return {"runs": runs, "windows": tmp_path / "windows.csv", "store": store,
            "out": tmp_path / "figures", "captions": captions, "use_git": False}


def draw(w, **change):
    return G.render(**{**w, **change}, log=lambda *a: None)


def written(w) -> list:
    return sorted(p.name for p in Path(w["out"]).glob("*")) if Path(w["out"]).exists() else []


def test_draws_the_four_figures(tmp_path, tables):
    w = world(tmp_path, tables)
    rec = draw(w)
    assert written(w) == sorted(G.OUTPUTS)
    assert rec["printed"] == w["captions"]
    assert rec["frame"]["pixels_from_30_days"] == 63 and rec["frame"]["pixels"] == 64
    assert set(rec["outputs"]) == set(G.FIGS)
    assert json.loads((w["out"] / G.RECORD).read_text())["printed"]["covered_30"] == "98%"


def test_the_captions_hold_claims_values():
    assert G.CAPTIONS["primary"] == "+0.005" and G.CAPTIONS["colors at 10 m"] == "+0.013"
    assert G.CAPTIONS["pixels with S4"] == "+0.008" and G.CAPTIONS["covered_30"] == "99%"
    assert set(G.CAPTIONS) == set(G.CONTRASTS) | {"threshold", "frame", "covered_30", "year"}


def test_contrasts_match_the_analysis_where_it_imports():
    pytest.importorskip("rasterio")
    A = importlib.import_module("pixels_or_colors_analysis")
    assert G.CONTRASTS == A.CONTRASTS


def test_a_changed_fold_value_stops(tmp_path, tables):
    w = world(tmp_path, tables)
    p = w["runs"] / "fold_level.csv"
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        if (r["method"], r["epoch"], r["contrast"], r["measure"]) == \
                ("per quarter", "120", "primary", "miou"):
            r["NE"] = repr(float(r["NE"]) + 1e-9)
    with open(p, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with pytest.raises(G.CheckFailed, match="primary miou NE epoch 120"):
        draw(w)
    assert written(w) == []


def test_a_headline_off_in_the_third_decimal_stops(tmp_path, tables):
    w = world(tmp_path, tables)
    p = w["runs"] / "analysis.txt"
    text = p.read_text()
    old = [ln for ln in text.splitlines() if ln.startswith("  colors at 10 m: ")][0]
    v = old.split(": ")[1].split(" ")[0]
    new = old.replace(v, G.fmt(float(v) + 0.001), 1)
    p.write_text(text.replace(old, new, 1))
    with pytest.raises(G.CheckFailed, match="colors at 10 m miou epoch 120"):
        draw(w)
    assert written(w) == []


def test_a_cell_off_by_a_little_stops(tmp_path, tables):
    w = world(tmp_path, tables)
    p = w["runs"] / "cell_level.csv"
    rows = list(csv.DictReader(open(p)))
    i = next(k for k, r in enumerate(rows) if r["epoch"] == str(D.PRIMARY_EPOCH))
    rows[i]["iou_water"] = repr(float(rows[i]["iou_water"]) + 1e-6)
    with open(p, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with pytest.raises(G.CheckFailed, match="iou:water"):
        draw(w)
    assert written(w) == []


def test_a_store_file_one_byte_different_stops(tmp_path, tables):
    w = world(tmp_path, tables)
    f = w["store"] / "frames" / f"{CUBE}_{DAY}.npz"
    b = bytearray(f.read_bytes())
    b[-1] ^= 1
    f.write_bytes(bytes(b))
    with pytest.raises(G.CheckFailed, match="SHA-256"):
        draw(w)
    assert written(w) == []


def test_a_coverage_count_off_by_one_stops(tmp_path, tables):
    w = world(tmp_path, tables)
    write_windows(w["windows"], 62)
    with pytest.raises(G.CheckFailed, match="pixels from 30 days"):
        draw(w)
    assert written(w) == []


def test_acquisitions_of_two_years_stop(tmp_path, tables):
    w = world(tmp_path, tables)
    write_frame(w["store"], w["runs"], 63, ITEMS + [ITEMS[0].replace("2018", "2017", 1)])
    with pytest.raises(G.CheckFailed, match="years"):
        draw(w)
    assert written(w) == []


def test_a_caption_off_in_the_last_digit_stops(tmp_path, tables):
    w = world(tmp_path, tables)
    cap = dict(w["captions"])
    cap["primary"] = cap["primary"][:-1] + str((int(cap["primary"][-1]) + 1) % 10)
    with pytest.raises(G.CheckFailed, match="primary"):
        draw(w, captions=cap)
    assert written(w) == []


def test_existing_figures_need_replace(tmp_path, tables):
    w = world(tmp_path, tables)
    draw(w)
    with pytest.raises(G.CheckFailed, match="already exist"):
        draw(w)
    draw(w, replace=True)
