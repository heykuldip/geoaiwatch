"""Draw the real-days post's four figures from the committed results.

    python posts/2026-12-real-days/scripts/real_days_figures.py

Reads runs/ (cell_level.csv, fold_level.csv, analysis.txt, seed_spread.json and
composites.sha256), the gap-filling post's windows.csv, block_coverage.csv and label_cells.csv,
and, for figure 1 alone, one frame of the composites' store; computes no estimand. Every value a
figure draws is read from one file and recomputed from another, and every number it prints is
checked against CAPTIONS; a failed check stops it with nothing written. Figure 1's frame, by
windows.csv: the one with the most pixels that have no fully-actual day in days 1-30 before the
label date, the earliest date and then the first place on a tie; it stops if no frame has any.
Writes the
four figures and figures.json (the commit, the SHA-256 of every file read and written, the
software and the printed values) into figures/. It runs from a clean git checkout in which runs/
is committed; --replace redraws figures already in figures/.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_days_build as B  # noqa: E402
import real_days_design as D  # noqa: E402

FIGURES = D.POST / "figures"
FIGS = ("01_inputs.png", "02_contrasts.png", "03_classes.png", "04_epochs.png")
RECORD = "figures.json"
OUTPUTS = FIGS + (RECORD,)
RUN_FILES = ("cell_level.csv", "fold_level.csv", "analysis.txt", "seed_spread.json",
             "composites.sha256")
CODE_FILES = (Path(__file__), Path(B.__file__), Path(D.__file__))
ARMS = tuple(a for a, _ in D.ARMS)
SHOWN = {"baseline": "Baseline", "h30": "H30", "h60": "H60", "h90": "H90"}
CUMULATIVE = (("h30", "baseline"), ("h60", "baseline"), ("h90", "baseline"))
INCREMENTS = (("h30", "baseline"), ("h60", "h30"), ("h90", "h60"))
CONTRASTS = CUMULATIVE + INCREMENTS[1:]
TOLERANCE = 1e-12

STYLE = {"figure.dpi": 140, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
         "axes.titlesize": 10, "axes.titleweight": "regular"}
ATTRIB = ("Planet Fusion © 2021 Planet Labs Inc. / DynamicEarthNet "
          "(Toker et al. 2022) · CC BY-SA 4.0 · modified")
HUE = {"h30": "#E69F00", "h60": "#56B4E9", "h90": "#0072B2"}
UNCOVERED = np.array([0.6, 0.6, 0.6])
MINUS = "\u2212"
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}

# The numbers the figures print, as the results give them; a difference stops the render.
CAPTIONS = {
    "h30 - baseline": "+0.006", "h60 - baseline": "+0.015", "h90 - baseline": "+0.021",
    "h60 - h30": "+0.009", "h90 - h60": "+0.006",
    "iou:agriculture": "+0.038", "iou:forest_veg": "+0.019", "iou:impervious": "+0.009",
    "iou:soil": "+0.014", "iou:water": "+0.026",
    "threshold": "+0.020",
    "frame": "Renshou, 2019-12-01",
    "covered:block_1_30": "24%", "covered:block_31_60": "100%", "covered:block_61_90": "100%",
    "status": "entirely filled in all four quarters",
}


class CheckFailed(RuntimeError):
    pass


def name(a: str, b: str) -> str:
    return f"{a} - {b}"


def shown(a: str, b: str) -> str:
    return f"{SHOWN[a]} {MINUS} {SHOWN[b]}"


def signed(v: float) -> str:
    s = f"{v:+.3f}"
    return s if s not in ("-0.000", "+0.000") else "0.000"


def pct(n: int, d: int) -> str:
    """A share as a whole percentage, one decimal below 1%, and 100% or 0% only when exact."""
    if n == d:
        return "100%"
    if n == 0:
        return "0%"
    x = 100 * n / d
    if x < 1:
        return f"{x:.1f}%" if round(x, 1) > 0 else "less than 0.1%"
    r = round(x)
    return f"{r}%" if r < 100 else "more than 99%"


# reading

def read_rows(path: Path) -> list:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_cells(path: Path, design) -> dict:
    """Per fold, seed, place, date, arm and epoch: mIoU, IoU by class, the confusion matrix and
    the quarter's label-date status; each key once, every quarter its fold's."""
    out = {}
    classes = list(design.classes)
    for r in read_rows(path):
        if r["quarter"] != r["fold"]:
            raise CheckFailed(f"{r['cube']} {r['date']}: quarter {r['quarter']} in fold "
                              f"{r['fold']}")
        key = (r["fold"], int(r["seed"]), r["cube"], r["date"], r["arm"], int(r["epoch"]))
        if key in out:
            raise CheckFailed(f"{key}: repeated")
        cm = np.array(json.loads(r["confusion"]), np.int64)
        if cm.shape != (len(classes), len(classes)):
            raise CheckFailed(f"{key}: a confusion matrix of shape {cm.shape}")
        out[key] = {"miou": float(r["miou"]), "status": r["status"], "cm": cm,
                    "iou": {c: float(r[f"iou_{c}"]) for c in classes}}
    return out


def quarters_of(cells: dict, design) -> dict:
    q = {f: sorted({(k[2], k[3]) for k in cells if k[0] == f}) for f in D.FOLDS}
    n = design.n_quarters // len(D.FOLDS)
    want = {(f, s, c, d, a, e) for f in D.FOLDS for s in D.SEEDS for c, d in q[f] for a in ARMS
            for e in D.EVAL_EPOCHS}
    bad = [f"{f}: {len(v)} quarters, not {n}" for f, v in q.items() if len(v) != n]
    bad += [f"{k}: missing" for k in sorted(want - set(cells))[:10]]
    bad += [f"{k}: not a key of the design" for k in sorted(set(cells) - want)[:10]]
    if bad:
        raise CheckFailed("; ".join(bad))
    return q


def read_fold_level(path: Path) -> dict:
    out = {}
    for r in read_rows(path):
        out[(r["aggregation"], r["set"], int(r["epoch"]), r["contrast"], r["measure"],
             r["fold"])] = float(r["value"])
    return out


def read_report(text: str) -> dict:
    """The three-decimal means analysis.txt prints for mIoU and IoU contrasts, by epoch, and the
    pooled-confusion means."""
    out, section = {}, None
    for line in text.splitlines():
        if line.startswith(("PRIMARY", "SECONDARY", "SENSITIVITY", "Confusion", "DESCRIPTIVE",
                            "EXPECTATIONS")):
            section = line
            continue
        parts = line.split()
        if section is None or len(parts) < 5 or parts[1] != "-" or \
                not (parts[3] == "miou" or parts[3].startswith("iou:")):
            continue
        key = (name(parts[0], parts[2]), parts[3])
        if section.startswith("SENSITIVITY: pooled confusion") and parts[4] == "mean":
            out[("pooled",) + key] = parts[5]
        elif section.startswith("SECONDARY"):
            out[(D.PRIMARY_EPOCH,) + key] = parts[4].rstrip("*")
        elif section.startswith("SENSITIVITY: epoch "):
            out[(int(section.split()[2].rstrip(",")),) + key] = parts[4].rstrip("*")
    return out


# recomputing

def measure(cell: dict, m: str) -> float:
    return cell["miou"] if m == "miou" else cell["iou"][m.split(":")[1]]


def fold_value(cells, quarters, f, a, b, m, ep) -> float:
    v = [sum(measure(cells[(f, s, c, d, a, ep)], m) - measure(cells[(f, s, c, d, b, ep)], m)
             for s in D.SEEDS) / len(D.SEEDS) for c, d in quarters[f]]
    return sum(v) / len(v)


def seed_value(cells, quarters, f, s, a, b, ep) -> float:
    v = [cells[(f, s, c, d, a, ep)]["miou"] - cells[(f, s, c, d, b, ep)]["miou"]
         for c, d in quarters[f]]
    return sum(v) / len(v)


def iou_of(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - tp
    return np.where(union > 0, tp / np.where(union > 0, union, 1), np.nan)


def pooled_value(cells, quarters, f, a, b, m, ep, classes) -> float:
    v = []
    for s in D.SEEDS:
        ia, ib = (iou_of(sum(cells[(f, s, c, d, arm, ep)]["cm"] for c, d in quarters[f]))
                  for arm in (a, b))
        if m == "miou":
            v.append(float(ia.mean() - ib.mean()))
        else:
            i = classes.index(m.split(":")[1])
            v.append(float(ia[i] - ib[i]))
    return sum(v) / len(v)


def checked_values(cells, quarters, folds, spread, report, design) -> dict:
    """Every value the figures draw, recomputed from the cells and compared with fold_level.csv,
    seed_spread.json and analysis.txt."""
    classes = list(design.classes)
    measures = ["miou"] + [f"iou:{c}" for c in classes]
    bad, worst, vals = [], 0.0, {"fold": {}, "seed": {}, "pooled": {}}
    for ep in D.EVAL_EPOCHS:
        for a, b in CONTRASTS:
            for m in measures:
                for f in D.FOLDS:
                    v = fold_value(cells, quarters, f, a, b, m, ep)
                    ref = folds.get(("quarter", "all", ep, name(a, b), m, f))
                    if ref is None:
                        bad.append(f"{name(a, b)} {m} {f} epoch {ep}: not in fold_level.csv")
                        continue
                    worst = max(worst, abs(v - ref) if abs(v - ref) <= TOLERANCE else float("inf"))
                    vals["fold"][(ep, name(a, b), m, f)] = ref
    ep = D.PRIMARY_EPOCH
    for a, b in CONTRASTS:
        for m in measures:
            for f in D.FOLDS:
                v = pooled_value(cells, quarters, f, a, b, m, ep, classes)
                ref = folds.get(("pooled", "all", ep, name(a, b), m, f))
                if ref is None:
                    bad.append(f"pooled {name(a, b)} {m} {f}: not in fold_level.csv")
                    continue
                worst = max(worst, abs(v - ref) if abs(v - ref) <= TOLERANCE else float("inf"))
                vals["pooled"][(name(a, b), m, f)] = ref
    rows = {(r["contrast"], r["fold"]): r for r in spread.get("rows", [])}
    if spread.get("epoch") != ep or set(rows) != {(name(a, b), f) for a, b in CONTRASTS
                                                  for f in D.FOLDS}:
        bad.append("seed_spread.json isn't the five contrasts in four folds at the primary epoch")
    else:
        for a, b in CONTRASTS:
            for f in D.FOLDS:
                for s in D.SEEDS:
                    v = seed_value(cells, quarters, f, s, a, b, ep)
                    ref = rows[(name(a, b), f)]["seeds"].get(str(s))
                    if not isinstance(ref, float):
                        bad.append(f"seed_spread.json {name(a, b)} {f} seed {s}: {ref}")
                        continue
                    worst = max(worst, abs(v - ref) if abs(v - ref) <= TOLERANCE else float("inf"))
                    vals["seed"][(name(a, b), f, s)] = ref
    if bad:
        raise CheckFailed("; ".join(bad[:20]))
    if worst > TOLERANCE:
        raise CheckFailed(f"a value differs from its recomputation by {worst}")
    heads = {}
    for e in D.EVAL_EPOCHS:
        for a, b in CONTRASTS:
            for m in measures if e == ep else ["miou"]:
                mean = sum(vals["fold"][(e, name(a, b), m, f)] for f in D.FOLDS) / len(D.FOLDS)
                heads[(e, name(a, b), m)] = mean
                if report.get((e, name(a, b), m)) != f"{mean:+.3f}":
                    bad.append(f"{name(a, b)} {m} epoch {e}: {mean:+.3f}, analysis.txt "
                               f"{report.get((e, name(a, b), m))}")
    for m in measures:
        mean = sum(vals["pooled"][("h90 - baseline", m, f)] for f in D.FOLDS) / len(D.FOLDS)
        if report.get(("pooled", "h90 - baseline", m)) != f"{mean:+.3f}":
            bad.append(f"pooled {m}: {mean:+.3f}, analysis.txt "
                       f"{report.get(('pooled', 'h90 - baseline', m))}")
    if bad:
        raise CheckFailed("; ".join(bad[:20]))
    vals["head"] = heads
    return vals


# figure 1's frame

def pick_frame(design, windows: dict) -> tuple:
    """The frame with the most pixels not covered in days 1-30, the earliest date and then the
    first place on a tie; with its uncovered pixels per block."""
    best = None
    for i, p in enumerate(design.places):
        for d in design.label_dates:
            gaps = []
            for a, b in design.blocks:
                rows = [windows[(p.cube, d.isoformat(), q, f"block_{a}_{b}")]
                        for q, _, _ in design.quarters]
                gaps.append(sum(int(r["n_pixels"]) - int(r["n_covered"]) for r in rows))
            key = (-gaps[0], d, i)
            if best is None or key < best[0]:
                best = (key, p, d, gaps)
    if best is None or best[3][0] == 0:
        raise CheckFailed("no frame has uncovered pixels in days 1-30")
    return best[1], best[2], best[3]


def read_frame(store: Path, manifest: Path, cube: str, day: str) -> tuple:
    """A store file, its bytes checked against the committed manifest before they are read."""
    fname = f"{cube}_{day}.npz"
    listed = {}
    for line in manifest.read_text().splitlines():
        h, n = line.split("  ", 1)
        listed[n] = h
    raw, sha = B.read_once(store / fname)
    if listed.get(fname) != sha:
        raise CheckFailed(f"{fname}: SHA-256 {sha}, the manifest lists {listed.get(fname)}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}, fname, sha


def frame_facts(design, arrays: dict, cube: str, day: str, refs: dict, cells: dict) -> dict:
    """Each quarter's covered pixels per block against windows.csv, and its status against
    label_cells.csv and cell_level.csv; the frame's covered shares."""
    masks, bad = arrays["masks"], []
    for q, sl in design.slices().items():
        key = (cube, day, q)
        for i, (a, b) in enumerate(design.blocks):
            ref = int(refs["windows"][key + (f"block_{a}_{b}",)]["n_covered"])
            if int(masks[i][sl].sum()) != ref:
                bad.append(f"{key} block {a}-{b}: {int(masks[i][sl].sum())} covered, not {ref}")
        st = B.status_of(refs["label_cells"][key])
        seen = {c["status"] for k, c in cells.items() if (k[2], k[3], k[0]) == key}
        if seen != {st}:
            bad.append(f"{key}: status {st} in label_cells.csv, {sorted(seen)} in cell_level.csv")
    if bad:
        raise CheckFailed("; ".join(bad))
    total = masks.shape[1] * masks.shape[2]
    statuses = [B.status_of(refs["label_cells"][(cube, day, q)]) for q, _, _ in design.quarters]
    return {"covered": {f"block_{a}_{b}": (int(masks[i].sum()), total)
                        for i, (a, b) in enumerate(design.blocks)},
            "statuses": dict(zip([q for q, _, _ in design.quarters], statuses))}


def status_words(statuses: dict) -> str:
    words = {"fully_actual": "fully actual", "entirely_filled": "entirely filled",
             "other": "partly filled"}
    if len(set(statuses.values())) == 1:
        return f"{words[next(iter(statuses.values()))]} in all four quarters"
    return ", ".join(f"{q} {words[s]}" for q, s in statuses.items())


# drawing

def stretch(rgb: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    a = (rgb.astype(np.float64) - lo[:, None, None]) / np.maximum(hi - lo, 1e-9)[:, None, None]
    return (np.clip(a, 0, 1) ** 0.75).transpose(1, 2, 0)


def footer(fig, text: str, room: float) -> None:
    fig.text(0.5, 0.01, text, ha="center", va="bottom", fontsize=6.5, color="#555555", wrap=True)
    fig.get_layout_engine().set(rect=(0, room, 1, 1 - room))


def figure_inputs(path, design, arrays, place, day, facts, printed) -> None:
    sr = arrays["label_sr"].astype(np.float64)
    rgb = sr[[D.SR_TO_RGBN[i] for i in range(3)]]
    lo = np.array([np.percentile(rgb[i], 1) for i in range(3)])
    hi = np.array([np.percentile(rgb[i], 99) for i in range(3)])
    panels = [(stretch(rgb, lo, hi), f"Map date, {day}")]
    for i, (a, b) in enumerate(design.blocks):
        img = stretch(arrays["composites"][4 * i: 4 * i + 3], lo, hi)
        img[arrays["masks"][i] == 0] = UNCOVERED
        panels.append((img, f"Days {a}\u2013{b} before\n"
                            f"{printed[f'covered:block_{a}_{b}']} of pixels covered"))
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.4), layout="constrained")
    h = design.tile // 2
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, interpolation="none")
        ax.axhline(h - 0.5, color="white", lw=0.6)
        ax.axvline(h - 0.5, color="white", lw=0.6)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    which = (f"of the {design.n_frames} frames, the one with the most pixels that have no "
             "fully-actual day in the 30 days before the map date")
    footer(fig, (f"{printed['frame']}: {which}. Each composite is the median, pixel by pixel, "
                 "of the fully-actual days in its 30-day window; gray marks pixels with none. The "
                 f"map-date image is {printed['status']}; every model takes it as the benchmark "
                 "gives it, filled pixels included.\nOne stretch for all four panels, from the "
                 f"map-date image.\n{ATTRIB}"), room=0.22)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def dots(ax, x, folds, seeds, hue, head) -> None:
    jit = np.linspace(-0.12, 0.12, len(seeds))
    ax.scatter(x + jit, seeds, s=9, color=hue, alpha=0.45, lw=0)
    ax.scatter(np.full(len(folds), x), folds, s=26, facecolor="white", edgecolor=hue, lw=1.2,
               zorder=3)
    ax.plot([x - 0.25, x + 0.25], [head, head], color=hue, lw=2.4, zorder=4)


def guides(ax, printed) -> None:
    ax.axhline(0, color="#333333", lw=0.8)
    ax.axhline(D.THRESHOLD, color="#333333", lw=0.8, ls="--")
    ax.text(ax.get_xlim()[1], D.THRESHOLD, f" {printed['threshold'].replace('-', MINUS)}, "
            "practical interest,\n not significance", va="center", ha="left", fontsize=7)


def figure_contrasts(path, design, vals, printed) -> None:
    ep = D.PRIMARY_EPOCH
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained", sharey=True)
    for ax, pairs, title in ((axes[0], CUMULATIVE, "Each model with history against the "
                                                   "baseline"),
                             (axes[1], INCREMENTS, "Each older month added")):
        for x, (a, b) in enumerate(pairs):
            n = name(a, b)
            folds = [vals["fold"][(ep, n, "miou", f)] for f in D.FOLDS]
            seeds = [vals["seed"][(n, f, s)] for f in D.FOLDS for s in D.SEEDS]
            head = vals["head"][(ep, n, "miou")]
            dots(ax, x, folds, seeds, HUE[a], head)
            ax.text(x + 0.3, head, printed[n].replace("-", MINUS), va="center", fontsize=8,
                    bbox=LABEL_BOX, zorder=5)
        ax.set_xticks(range(len(pairs)), [shown(a, b) for a, b in pairs])
        ax.set_xlim(-0.6, len(pairs) - 0.2)
        ax.set_title(title)
    axes[0].set_ylabel(f"\u0394mIoU, epoch {ep}")
    guides(axes[1], printed)
    axes[0].axhline(0, color="#333333", lw=0.8)
    axes[0].axhline(D.THRESHOLD, color="#333333", lw=0.8, ls="--")
    handles = [plt.Line2D([], [], marker="o", ls="", color="#777777", alpha=0.45, ms=4),
               plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#777777", ms=6),
               plt.Line2D([], [], color="#777777", lw=2.4)]
    fig.legend(handles, ["one fold and seed (12)", "one fold (4)",
                         "mean of the four folds"], loc="outside upper center", ncol=3,
               frameon=False, fontsize=7.5)
    footer(fig, ("Contrasts within each test quarter, averaged over seeds 0, 1 and 2; the "
                 f"{design.n_quarters // len(D.FOLDS)} quarters of a fold weighted equally; "
                 "the four folds hold out the four quarters of every frame in turn.\nThe "
                 "three increments on the right sum to H90 " + MINUS + " Baseline.\n" + ATTRIB),
           room=0.17)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


# The class names as the post writes them; the code's names elsewhere.
CLASS_NAMES = {"forest_veg": "forest and other\nvegetation"}


def figure_classes(path, design, vals, printed) -> None:
    ep, n = D.PRIMARY_EPOCH, "h90 - baseline"
    fig, ax = plt.subplots(figsize=(7.5, 3.6), layout="constrained")
    for x, c in enumerate(design.classes):
        m = f"iou:{c}"
        folds = [vals["fold"][(ep, n, m, f)] for f in D.FOLDS]
        head = vals["head"][(ep, n, m)]
        ax.scatter(np.full(4, x), folds, s=26, facecolor="white", edgecolor=HUE["h90"], lw=1.2,
                   zorder=3)
        ax.plot([x - 0.25, x + 0.25], [head, head], color=HUE["h90"], lw=2.4, zorder=4)
        pooled = sum(vals["pooled"][(n, m, f)] for f in D.FOLDS) / len(D.FOLDS)
        ax.scatter([x + 0.32], [pooled], marker="D", s=22, facecolor="none", edgecolor="#333333",
                   lw=1.0, zorder=3)
    ax.set_xticks(range(len(design.classes)),
                  [f"{CLASS_NAMES.get(c, c)}\n{printed[f'iou:{c}'].replace('-', MINUS)}"
                   for c in design.classes])
    ax.set_xlim(-0.6, len(design.classes) - 0.3)
    ax.set_ylabel(f"\u0394IoU, H90 {MINUS} Baseline, epoch {ep}")
    guides(ax, printed)
    handles = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=HUE["h90"], ms=6),
               plt.Line2D([], [], color=HUE["h90"], lw=2.4),
               plt.Line2D([], [], marker="D", ls="", mfc="none", mec="#333333", ms=5)]
    fig.legend(handles, ["one fold (4)", "mean of the four folds (printed under each class)",
                         "pooled confusion, mean of the four folds (sensitivity)"],
               loc="outside upper center", ncol=3, frameon=False, fontsize=7.5)
    footer(fig, ("Per-quarter IoU contrasts averaged as in the main result; the pooled values "
                 "sum each fold's confusion matrices over its quarters first.\n" + ATTRIB),
           room=0.14)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def figure_epochs(path, vals, printed) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    eps = list(D.EVAL_EPOCHS)
    for a, b in CUMULATIVE:
        n = name(a, b)
        fv = np.array([[vals["fold"][(e, n, "miou", f)] for f in D.FOLDS] for e in eps])
        ax.fill_between(eps, fv.min(1), fv.max(1), color=HUE[a], alpha=0.15, lw=0)
        ax.plot(eps, [vals["head"][(e, n, "miou")] for e in eps], color=HUE[a], marker="o",
                ms=4, label=shown(a, b))
    ax.axhline(0, color="#333333", lw=0.8)
    ax.axhline(D.THRESHOLD, color="#333333", lw=0.8, ls="--")
    ax.axvline(D.PRIMARY_EPOCH, color="#999999", lw=0.8, ls=":")
    ax.set_xticks(eps)
    ax.set_xlabel("epoch (120 is the primary, fixed before training)")
    ax.set_ylabel("\u0394mIoU over the baseline")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    footer(fig, ("Lines: the mean of the four fold values; bands: their range. Dashed: "
                 f"{printed['threshold']}, practical interest, not significance.\n{ATTRIB}"),
           room=0.14)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


# the run

def git_state() -> dict:
    head = subprocess.run(["git", "-C", str(D.REPO), "rev-parse", "HEAD"], capture_output=True,
                          text=True)
    dirty = subprocess.run(["git", "-C", str(D.REPO), "status", "--porcelain",
                            "--untracked-files=no"], capture_output=True, text=True)
    if head.returncode or dirty.returncode:
        return {"commit": None, "clean": None}
    return {"commit": head.stdout.strip(), "clean": dirty.stdout.strip() == ""}


def untracked(paths) -> list:
    return [Path(p).name for p in paths if subprocess.run(
        ["git", "-C", str(D.REPO), "ls-files", "--error-unmatch", "--", str(Path(p).resolve())],
        capture_output=True).returncode]


def render(design=D.DESIGN, runs: Path = D.RUNS, refs: dict = None, store: Path = D.STORE,
           out: Path = FIGURES, captions: dict = None, use_git: bool = True, replace=False,
           log=print) -> dict:
    runs, out = Path(runs), Path(out)
    refs = dict(D.REFERENCES) if refs is None else refs
    captions = CAPTIONS if captions is None else captions
    existing = [n for n in OUTPUTS if (out / n).exists()]
    if existing and not replace:
        raise CheckFailed(f"{existing} already exist; --replace redraws them")
    reads = [runs / n for n in RUN_FILES] + [refs[k] for k in ("windows", "block_coverage",
                                                               "label_cells")]
    state = {"commit": None, "clean": None, "git": "not used"}
    if use_git:
        state = git_state()
        if not state["commit"] or state["clean"] is not True:
            raise CheckFailed(f"not a clean git checkout: {state}")
        missing = untracked(reads + list(CODE_FILES))
        if missing:
            raise CheckFailed(f"not committed: {missing}")
    hashes = {B.relative(p, D.REPO) if Path(p).resolve().is_relative_to(D.REPO) else Path(p).name:
              B.sha256(p) for p in reads}
    code = {B.relative(p, D.REPO): B.sha256(p) for p in CODE_FILES}
    rows, _ = B.references(design, {k: refs[k] for k in ("windows", "block_coverage",
                                                          "label_cells")})
    cells = read_cells(runs / "cell_level.csv", design)
    quarters = quarters_of(cells, design)
    vals = checked_values(cells, quarters, read_fold_level(runs / "fold_level.csv"),
                          json.loads((runs / "seed_spread.json").read_text()),
                          read_report((runs / "analysis.txt").read_text()), design)
    place, day, gaps = pick_frame(design, rows["windows"])
    arrays, fname, fsha = read_frame(store, runs / "composites.sha256", place.cube,
                                     day.isoformat())
    facts = frame_facts(design, arrays, place.cube, day.isoformat(), rows, cells)
    ep = D.PRIMARY_EPOCH
    printed = {name(a, b): signed(vals["head"][(ep, name(a, b), "miou")]) for a, b in CONTRASTS}
    printed.update({f"iou:{c}": signed(vals["head"][(ep, "h90 - baseline", f"iou:{c}")])
                    for c in design.classes})
    printed["threshold"] = f"{D.THRESHOLD:+.3f}"
    printed["frame"] = f"{place.name}, {day.isoformat()}"
    printed.update({f"covered:{k}": pct(*v) for k, v in facts["covered"].items()})
    printed["status"] = status_words(facts["statuses"])
    if printed != captions:
        diff = sorted(k for k in set(printed) | set(captions) if printed.get(k) != captions.get(k))
        raise CheckFailed("printed values differ from the captions: " + "; ".join(
            f"{k}: {printed.get(k)} against {captions.get(k)}" for k in diff))
    tmp = out / f".drawing-{os.getpid()}"
    tmp.mkdir(parents=True)
    try:
        with mpl.rc_context(STYLE):
            figure_inputs(tmp / FIGS[0], design, arrays, place, day.isoformat(), facts, printed)
            figure_contrasts(tmp / FIGS[1], design, vals, printed)
            figure_classes(tmp / FIGS[2], design, vals, printed)
            figure_epochs(tmp / FIGS[3], vals, printed)
        if use_git and git_state() != state:
            raise CheckFailed("the checkout changed during the render")
        if {k: B.sha256(p) for k, p in zip(hashes, reads)} != hashes:
            raise CheckFailed("an input changed during the render")
        record = {"code": {**state, "files": code}, "inputs": hashes,
                  "frame": {"file": fname, "sha256": fsha,
                            "rule": "most pixels not covered in days 1-30 before the label "
                                    "date, by windows.csv",
                            "pixels_not_covered": dict(zip(
                                [f"block_{a}_{b}" for a, b in design.blocks], gaps))},
                  "printed": printed,
                  "outputs": {n: B.sha256(tmp / n) for n in FIGS},
                  "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                               "matplotlib": mpl.__version__}}
        (tmp / RECORD).write_text(json.dumps(record, indent=1) + "\n")
        out.mkdir(parents=True, exist_ok=True)
        for n in OUTPUTS:
            os.replace(tmp / n, out / n)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"every check passed; {len(OUTPUTS)} files written; figure 1: {printed['frame']}")
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replace", action="store_true")
    a = ap.parse_args(argv)
    try:
        render(replace=a.replace)
    except (CheckFailed, B.CheckFailed) as e:
        print(f"stopped: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
