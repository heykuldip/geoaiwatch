"""The real-days post's figures: drawn from a synthetic world whose tables are computed here with
pandas, and stopping, with nothing written, on an input broken so that every other compared
quantity stays equal."""
from __future__ import annotations

import csv
import datetime as dt
import importlib
import json

import numpy as np
import pandas as pd
import pytest

import real_days_fixtures as F

D, B = F.modules()
G = importlib.import_module("real_days_figures")
S = importlib.import_module("real_days_seed_spread")

FIELDS = ["fold", "seed", "cube", "place", "date", "quarter", "arm", "epoch", "status", "miou"]


def iou_of(cm):
    tp = np.diag(cm).astype(float)
    return tp / (cm.sum(0) + cm.sum(1) - tp)


def build_world(tmp_path, seed=3):
    """A small design's store, reference tables and results, with the captions they imply."""
    design0 = F.small_design(places=2, last=dt.date(2018, 6, 1))
    data = F.make_data(design0, seed)
    design = F.fitted(design0, data)
    refs = F.write_references(tmp_path / "refs", design, data)
    runs, store = tmp_path / "runs", tmp_path / "store"
    runs.mkdir()
    store.mkdir()
    index = {d: t for t, d in enumerate(design.days)}
    manifest = []
    for p in design.places:
        for d in design.label_dates:
            vals, masks = F.direct_composite(design, data, p.cube, d)
            path = store / f"{p.cube}_{d.isoformat()}.npz"
            B.save_frame(path, {"label_sr": data.sr[p.cube][index[d]],
                                "composites": vals.astype(np.float32), "masks": masks,
                                "label": np.zeros((F.TILE, F.TILE), np.uint8)})
            manifest.append(f"{B.sha256(path)}  {path.name}\n")
    (runs / "composites.sha256").write_text("".join(sorted(manifest, key=lambda x: x[66:])))
    labels = {(r["cube"], r["date"], r["quarter"]): B.status_of(r)
              for r in csv.DictReader(open(refs["label_cells"]))}
    classes = list(design.classes)
    rng = np.random.default_rng(seed)
    rows = []
    for f in D.FOLDS:
        for s in D.SEEDS:
            for p in design.places:
                for d in design.label_dates:
                    for a in G.ARMS:
                        for e in D.EVAL_EPOCHS:
                            cm = rng.integers(1, 40, (5, 5))
                            cm[np.diag_indices(5)] += rng.integers(40, 200, 5)
                            iou = iou_of(cm)
                            rows.append({"fold": f, "seed": s, "cube": p.cube, "place": p.name,
                                         "date": d.isoformat(), "quarter": f, "arm": a,
                                         "epoch": e,
                                         "status": labels[(p.cube, d.isoformat(), f)],
                                         "miou": repr(float(iou.mean())),
                                         **{f"iou_{c}": repr(float(v))
                                            for c, v in zip(classes, iou)},
                                         "confusion": json.dumps(cm.tolist(),
                                                                 separators=(",", ":"))})
    write_csv(runs / "cell_level.csv", rows)
    cells = pd.DataFrame(rows)
    cells["miou"] = cells["miou"].astype(float)
    for c in classes:
        cells[f"iou_{c}"] = cells[f"iou_{c}"].astype(float)
    folds, report = fold_tables(cells, classes)
    write_csv(runs / "fold_level.csv", folds)
    (runs / "analysis.txt").write_text(report)
    spread, _ = S.spread(S.read_cells(runs / "cell_level.csv"),
                         S.read_fold_values(runs / "fold_level.csv"),
                         len(design.places) * len(design.label_dates))
    (runs / "seed_spread.json").write_text(json.dumps({"epoch": 120, "rows": spread}))
    captions = expected_captions(design, refs, store, folds)
    return design, refs, runs, store, captions


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fold_tables(cells, classes):
    """fold_level.csv's quarter and pooled rows, and analysis.txt's lines, with pandas."""
    measures = {"miou": "miou", **{f"iou:{c}": f"iou_{c}" for c in classes}}
    rows, lines = [], {"sec": [], "pool": []}
    wide = cells.pivot_table(index=["fold", "seed", "cube", "date", "epoch"], columns="arm",
                             values=list(measures.values()))
    for e in D.EVAL_EPOCHS:
        for a, b in G.CONTRASTS:
            for m, col in measures.items():
                w = wide.xs(e, level="epoch")
                diff = (w[(col, a)] - w[(col, b)]).groupby(["fold", "cube", "date"]).mean()
                fv = diff.groupby("fold").mean()
                rows += [{"aggregation": "quarter", "set": "all", "epoch": e,
                          "contrast": f"{a} - {b}", "measure": m, "fold": f, "n_quarters": 0,
                          "value": repr(float(fv[f]))} for f in D.FOLDS]
                if e == 120 or m == "miou":
                    lines["sec" if e == 120 else e] = lines.get(
                        "sec" if e == 120 else e, []) + [
                        f"{a + ' - ' + b:<18}{m:<26}{fv[list(D.FOLDS)].mean():>+8.3f} x"]
    for a, b in G.CONTRASTS:
        for m in measures:
            per = []
            for f in D.FOLDS:
                v = []
                for s in D.SEEDS:
                    sub = cells[(cells.fold == f) & (cells.seed == s) & (cells.epoch == 120)]
                    ia, ib = (iou_of(sum(np.array(json.loads(x)) for x in
                                         sub[sub.arm == arm].confusion)) for arm in (a, b))
                    v.append(ia.mean() - ib.mean() if m == "miou" else
                             ia[classes.index(m[4:])] - ib[classes.index(m[4:])])
                per.append(float(np.mean(v)))
                rows.append({"aggregation": "pooled", "set": "all", "epoch": 120,
                             "contrast": f"{a} - {b}", "measure": m, "fold": f,
                             "n_quarters": 0, "value": repr(per[-1])})
            lines["pool"].append(f"{a + ' - ' + b:<18}{m:<26}mean {np.mean(per):+.3f}  folds")
    text = ["SECONDARY: every contrast, epoch 120, all test quarters", *lines["sec"], ""]
    for e in (20, 40, 80):
        text += [f"SENSITIVITY: epoch {e}, all test quarters", *lines[e], ""]
    text += ["SENSITIVITY: pooled confusion, epoch 120", *lines["pool"], ""]
    return rows, "\n".join(text) + "\n"


def expected_captions(design, refs, store, folds):
    w = pd.read_csv(refs["windows"], dtype={"date": str})
    w = w[w.window == "block_1_30"]
    w["gap"] = w.n_pixels - w.n_covered
    first = w.groupby(["cube", "date"]).gap.sum()
    order = {p.cube: i for i, p in enumerate(design.places)}
    cube, date = min(first.index, key=lambda k: (-first[k], k[1], order[k[0]]))
    place = {p.cube: p.name for p in design.places}[cube]
    with np.load(store / f"{cube}_{date}.npz") as z:
        masks = z["masks"]
    fv = pd.DataFrame(folds)
    fv = fv[(fv.aggregation == "quarter") & (fv.epoch == 120)]
    fv["value"] = fv["value"].astype(float)
    head = fv.groupby(["contrast", "measure"])["value"].mean()
    out = {f"{a} - {b}": G.signed(head[(f"{a} - {b}", "miou")]) for a, b in G.CONTRASTS}
    out.update({f"iou:{c}": G.signed(head[("h90 - baseline", f"iou:{c}")])
                for c in design.classes})
    out["threshold"] = "+0.020"
    out["frame"] = f"{place}, {date}"
    out.update({f"covered:block_{a}_{b}": G.pct(int(masks[i].sum()), masks[i].size)
                for i, (a, b) in enumerate(design.blocks)})
    st = {r["quarter"]: B.status_of(r) for r in csv.DictReader(open(refs["label_cells"]))
          if (r["cube"], r["date"]) == (cube, date)}
    out["status"] = G.status_words({q: st[q] for q, _, _ in design.quarters})
    return out


def render(world, out, **kw):
    design, refs, runs, store, captions = world
    kw = {"captions": captions, **kw}
    return G.render(design, runs, refs, store, out, use_git=False, log=lambda *_: None, **kw)


@pytest.fixture
def world(tmp_path):
    return build_world(tmp_path)


def test_draws_the_figures(world, tmp_path):
    out = tmp_path / "figures"
    rec = render(world, out)
    assert sorted(p.name for p in out.iterdir()) == sorted(G.OUTPUTS)
    assert rec["printed"] == world[4]
    assert json.loads((out / G.RECORD).read_text())["outputs"] == \
        {n: B.sha256(out / n) for n in G.FIGS}
    cube, date = captions_frame(world)
    assert rec["frame"]["file"] == f"{cube}_{date}.npz"


def broken(world, what):
    design, refs, runs, store, captions = world
    if what == "fold_level":
        rows = list(csv.DictReader(open(runs / "fold_level.csv")))
        r = next(x for x in rows if x["aggregation"] == "quarter" and x["epoch"] == "40")
        r["value"] = repr(float(r["value"]) + 1e-9)
        write_csv(runs / "fold_level.csv", rows)
    elif what == "pooled":
        rows = list(csv.DictReader(open(runs / "fold_level.csv")))
        r = next(x for x in rows if x["aggregation"] == "pooled")
        r["value"] = repr(float(r["value"]) + 1e-9)
        write_csv(runs / "fold_level.csv", rows)
    elif what == "seed":
        s = json.loads((runs / "seed_spread.json").read_text())
        s["rows"][3]["seeds"]["1"] += 1e-9
        (runs / "seed_spread.json").write_text(json.dumps(s))
    elif what == "report":
        t = (runs / "analysis.txt").read_text().splitlines()
        i = next(n for n, x in enumerate(t) if x.startswith("h90 - baseline    miou "))
        v = float(t[i].split()[4])
        t[i] = t[i].replace(f"{v:+.3f}", f"{v + 0.001:+.3f}", 1)
        (runs / "analysis.txt").write_text("\n".join(t) + "\n")
    elif what == "store":
        cube, date = captions_frame(world)
        p = store / f"{cube}_{date}.npz"
        b = bytearray(p.read_bytes())
        b[-5] ^= 1
        p.write_bytes(bytes(b))
    elif what == "coverage":
        cube, date = captions_frame(world)
        rows = list(csv.DictReader(open(refs["windows"])))
        block = [x for x in rows if (x["cube"], x["date"], x["window"]) ==
                 (cube, date, "block_61_90")]
        up = next(x for x in block if int(x["n_covered"]) < int(x["n_pixels"]))
        down = next(x for x in block if x is not up and int(x["n_covered"]) > 0)
        down["n_covered"] = str(int(down["n_covered"]) - 1)
        up["n_covered"] = str(int(up["n_covered"]) + 1)
        write_csv(refs["windows"], rows)
    elif what == "status":
        cube, date = captions_frame(world)
        rows = list(csv.DictReader(open(runs / "cell_level.csv")))
        r = next(x for x in rows if (x["cube"], x["date"]) == (cube, date))
        r["status"] = "other" if r["status"] != "other" else "fully_actual"
        write_csv(runs / "cell_level.csv", rows)
    elif what == "missing":
        rows = list(csv.DictReader(open(runs / "cell_level.csv")))
        write_csv(runs / "cell_level.csv", rows[:7] + rows[8:])
    elif what == "nan":
        rows = list(csv.DictReader(open(runs / "cell_level.csv")))
        rows[7]["miou"] = "nan"
        write_csv(runs / "cell_level.csv", rows)
    elif what == "caption":
        c = dict(captions)
        v = c["h90 - baseline"]
        c["h90 - baseline"] = v[:-1] + str((int(v[-1]) + 1) % 10)
        return c
    return captions


def captions_frame(world):
    place, date = world[4]["frame"].split(", ")
    cube = next(p.cube for p in world[0].places if p.name == place)
    return cube, date


@pytest.mark.parametrize("what", ["fold_level", "pooled", "seed", "report", "store", "coverage",
                                  "status", "missing", "nan", "caption"])
def test_a_broken_input_stops_the_render(world, tmp_path, what):
    captions = broken(world, what)
    out = tmp_path / "figures"
    with pytest.raises((G.CheckFailed, B.CheckFailed)):
        render(world, out, captions=captions)
    assert not out.exists() or not any(out.iterdir())


def test_existing_figures_are_kept(world, tmp_path):
    out = tmp_path / "figures"
    out.mkdir()
    (out / G.FIGS[0]).write_bytes(b"x")
    with pytest.raises(G.CheckFailed):
        render(world, out)
    assert (out / G.FIGS[0]).read_bytes() == b"x"
    render(world, out, replace=True)
    assert (out / G.FIGS[0]).read_bytes() != b"x"


BLOCKS = ("block_1_30", "block_31_60", "block_61_90")


def full_windows(design):
    return {(p.cube, d.isoformat(), q, b): {"n_pixels": "64", "n_covered": "64"}
            for p in design.places for d in design.label_dates for q, _, _ in design.quarters
            for b in BLOCKS}


def gap(win, cube, date, quarter, block, n):
    win[(cube, date, quarter, block)]["n_covered"] = str(64 - n)


def test_the_rule_takes_days_1_30_and_breaks_ties_by_date_then_place():
    design = F.small_design(places=2, last=dt.date(2018, 6, 1))
    win = full_windows(design)
    a, b = design.places[0].cube, design.places[1].cube
    late, early = design.label_dates[-1].isoformat(), design.label_dates[0].isoformat()
    gap(win, a, early, "NW", "block_31_60", 60)         # the most in all, none in days 1-30
    gap(win, a, late, "SW", "block_1_30", 10)
    gap(win, b, late, "SE", "block_1_30", 6)
    gap(win, b, late, "NE", "block_1_30", 4)
    gap(win, b, early, "SE", "block_1_30", 10)
    p, d, gaps = G.pick_frame(design, win)
    assert (p.cube, d.isoformat(), gaps) == (b, early, [10, 0, 0])
    gap(win, b, early, "SE", "block_1_30", 0)
    p, d, gaps = G.pick_frame(design, win)
    assert (p.cube, d.isoformat(), gaps) == (a, late, [10, 0, 0])


def test_the_rule_stops_when_no_frame_has_gaps_in_days_1_30():
    design = F.small_design(places=2, last=dt.date(2018, 6, 1))
    win = full_windows(design)
    gap(win, design.places[0].cube, design.label_dates[0].isoformat(), "NW", "block_31_60", 60)
    with pytest.raises(G.CheckFailed):
        G.pick_frame(design, win)


def test_shares():
    assert G.pct(100, 100) == "100%" and G.pct(0, 100) == "0%"
    assert G.pct(999, 1000) == "more than 99%" and G.pct(1, 1000) == "0.1%"
    assert G.pct(1, 100000) == "less than 0.1%" and G.pct(2436, 10000) == "24%"
