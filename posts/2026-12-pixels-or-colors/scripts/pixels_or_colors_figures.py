"""Draw Post 4's four figures from the committed results.

    python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_figures.py

Reads runs/ (cell_level.csv, fold_level.csv, analysis.txt, frames.sha256 and build_audit.json),
the count's artifacts/availability/windows.csv and, for figure 1 alone, one frame of the store;
computes no estimand. Every value a figure draws is read from one file and recomputed from
another, and every number it prints is checked against CAPTIONS; a failed check stops it with
nothing written. Figure 1 is Yangzhou 2018-04-01, its NW quarter, the near-infrared post's
example. Writes the four figures and figures.json (the commit, the SHA-256 of every file read and
written, the software and the printed values) into figures/. It runs from a clean git checkout in
which runs/ is committed; --replace redraws figures already in figures/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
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
import pixels_or_colors_design as D  # noqa: E402

FIGURES = D.POST / "figures"
FIGS = ("01_inputs.png", "02_contrasts.png", "03_classes.png", "04_epochs.png")
RECORD = "figures.json"
OUTPUTS = FIGS + (RECORD,)
RUN_FILES = ("cell_level.csv", "fold_level.csv", "analysis.txt", "frames.sha256",
             "build_audit.json")
CODE_FILES = (Path(__file__), Path(D.__file__))
ARMS = tuple(D.ARMS)
CLASSES = tuple(D.CLASSES)
TOLERANCE = 1e-12

# every contrast, as arms with signs, as the analysis defines it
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
TRADE = ("pixels with S4", "colors at 10 m", "primary")
REST = ("pixels", "pixels with S10", "colors at 3 m", "the composite's four at 3 m",
        "the composite's four at 10 m", "colors by pixel size", "the four bands by pixel size")
CLASS_PANELS = (("What 3 m pixels add, Fusion alone", ("pixels",)),
                ("What the six other bands add", ("colors at 3 m", "colors at 10 m")),
                ("What Sentinel-2's four bands add",
                 ("the composite's four at 3 m", "the composite's four at 10 m")))
OVER_TRAINING = TRADE
MEASURES = ("miou",) + tuple(f"iou:{c}" for c in CLASSES)

MINUS = "−"
SHOWN = {
    "pixels with S4": "What 3 m pixels add, beside the four bands\n(F3+S4) − (F10+S4)",
    "colors at 10 m": "What the six other bands add at 10 m\n(F10+S10) − (F10+S4)",
    "primary": "10 m with all ten bands against 3 m with four\n(F10+S10) − (F3+S4)",
    "pixels": "What 3 m pixels add, Fusion alone\nF3 − F10",
    "pixels with S10": "What 3 m pixels add, beside all ten bands\n(F3+S10) − (F10+S10)",
    "colors at 3 m": "What the six other bands add at 3 m\n(F3+S10) − (F3+S4)",
    "the composite's four at 3 m": "What Sentinel-2's four bands add at 3 m\n(F3+S4) − F3",
    "the composite's four at 10 m": "What Sentinel-2's four bands add at 10 m\n"
                                    "(F10+S4) − F10",
    "colors by pixel size": "The six bands' gain at 3 m less at 10 m",
    "the four bands by pixel size": "The four bands' gain at 10 m less at 3 m",
}
CLASS_NAMES = {"forest_veg": "forest and other vegetation"}

FRAME = ("6813_3313_13", "2018-04-01", "NW")
PLACE = {p.cube: p.name for p in D.PLACES}
# the composite's bands as stored: B02, B03, B04, B08, B05, B06, B07, B8A, B11, B12
TRUE_COLOR = tuple(D.BANDS.index(b) for b in ("B04", "B03", "B02"))
SWIR_COLOR = tuple(D.BANDS.index(b) for b in ("B11", "B8A", "B04"))
FUSION_RGB = tuple(D.FUSION_DISK.index(b) for b in ("red", "green", "blue"))

STYLE = {"figure.dpi": 140, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
         "axes.titlesize": 10, "axes.titleweight": "regular"}
ATTRIB = ("Planet Fusion © 2021 Planet Labs Inc. / DynamicEarthNet "
          "(Toker et al. 2022) · CC BY-SA 4.0 · modified")
HUE = {"3 m": "#0072B2", "10 m": "#E69F00", "both": "#555555"}
SIZE_OF = {"pixels": "both", "pixels with S4": "both", "pixels with S10": "both",
           "primary": "both", "colors at 3 m": "3 m", "colors at 10 m": "10 m",
           "colors by pixel size": "both", "the composite's four at 3 m": "3 m",
           "the composite's four at 10 m": "10 m", "the four bands by pixel size": "both"}
LINE_HUE = {"primary": "#000000", "colors at 10 m": "#E69F00", "pixels with S4": "#009E73"}
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}

# The numbers the figures print, as the results give them; a difference stops the render.
CAPTIONS = {
    "primary": "+0.005", "pixels with S4": "+0.008", "colors at 10 m": "+0.013",
    "pixels": "+0.014", "pixels with S10": "+0.007", "colors at 3 m": "+0.012",
    "the composite's four at 3 m": "+0.011", "the composite's four at 10 m": "+0.017",
    "colors by pixel size": "-0.001", "the four bands by pixel size": "+0.006",
    "threshold": "+0.020",
    "frame": "Yangzhou, 2018-04-01, NW quarter",
    "covered_30": "99%",
    "year": "2018",
}


class CheckFailed(RuntimeError):
    pass


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fmt(v, threshold: float = D.THRESHOLD) -> str:
    """As the analysis prints a value: three decimals where they show its sign and its side of the
    threshold, more where three would hide either; 0 as 0."""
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


def public(s: str) -> str:
    return s.replace("-", MINUS)


# reading

def read_rows(path: Path) -> list:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def number(s: str):
    v = float(s)
    return None if math.isnan(v) else v


def read_cells(path: Path) -> dict:
    """Per fold, seed, place, date, arm and epoch: mIoU and IoU by class, each key once, every
    quarter its fold's, and every key of the design present."""
    out = {}
    for r in read_rows(path):
        if r["quarter"] != r["fold"]:
            raise CheckFailed(f"{r['cube']} {r['date']}: quarter {r['quarter']} in fold "
                              f"{r['fold']}")
        key = (r["fold"], int(r["seed"]), r["cube"], r["date"], r["arm"], int(r["epoch"]))
        if key in out:
            raise CheckFailed(f"{key}: repeated")
        out[key] = {"miou": number(r["miou"]), **{f"iou:{c}": number(r[f"iou_{c}"])
                                                   for c in CLASSES}}
    return out


def quarters_of(cells: dict, places=None, dates=None) -> dict:
    places = [p.cube for p in D.PLACES] if places is None else places
    dates = [d.isoformat() for d in D.MAP_DATES] if dates is None else dates
    q = sorted((c, d) for c in places for d in dates)
    want = {(f, s, c, d, a, e) for f in D.FOLDS for s in D.SEEDS for c, d in q for a in ARMS
            for e in D.EVALUATION_EPOCHS}
    bad = [f"{k}: missing" for k in sorted(want - set(cells))[:10]]
    bad += [f"{k}: not a key of the design" for k in sorted(set(cells) - want, key=str)[:10]]
    if bad:
        raise CheckFailed("; ".join(bad))
    return {f: q for f in D.FOLDS}


def read_fold_level(path: Path) -> dict:
    """The per-quarter summaries over all test quarters: each fold's value and the mean."""
    out = {}
    for r in read_rows(path):
        if r["set"] != "all" or r["method"] != "per quarter" or r["contrast"] not in CONTRASTS \
                or r["measure"] not in MEASURES:
            continue
        key = (int(r["epoch"]), r["contrast"], r["measure"])
        if key in out:
            raise CheckFailed(f"fold_level.csv: {key} repeated")
        out[key] = {"folds": {f: None if r[f] == "" else float(r[f]) for f in D.FOLDS},
                    "mean": None if r["mean"] == "" else float(r["mean"])}
    return out


def read_report(text: str) -> dict:
    """The values analysis.txt prints: the contrasts' means at epoch 120, their per-class means,
    and the sensitivities' means of the primary, colors at 10 m and pixels with S4 by epoch."""
    out, section = {}, None
    for line in text.splitlines():
        if not line.startswith("  ") and line.strip():
            s = line.strip()
            if s.startswith("Epoch 120, all"):
                section = ("head", D.PRIMARY_EPOCH)
            elif s.startswith("Per-class"):
                section = ("class", D.PRIMARY_EPOCH)
            elif s.startswith("all, per quarter, epoch "):
                section = ("head", int(s.split("epoch ")[1].split(",")[0]))
            else:
                section = None
            continue
        if section is None or ": " not in line:
            continue
        name, rest = line.strip().split(": ", 1)
        if name not in CONTRASTS:
            continue
        if section[0] == "head":
            out[(section[1], name, "miou")] = rest.split(" ", 1)[0].rstrip("*")
        else:
            for item in rest.split(", "):
                c, v = item.rsplit(" ", 1)
                out[(section[1], name, f"iou:{c}")] = v.rstrip("*")
    return out


# recomputing

def fold_value(cells: dict, quarters: dict, f: str, combo: dict, m: str, ep: int):
    """The contrast per test quarter, averaged over the seeds, a quarter with an undefined score
    left out; then the mean over the fold's quarters."""
    vals = []
    for c, d in quarters[f]:
        per_seed = []
        for s in D.SEEDS:
            v = [cells[(f, s, c, d, a, ep)][m] for a in combo]
            if None in v:
                per_seed = None
                break
            per_seed.append(sum(w * x for w, x in zip(combo.values(), v)))
        if per_seed is not None:
            vals.append(sum(per_seed) / len(per_seed))
    return sum(vals) / len(vals) if vals else None


def checked_values(cells: dict, quarters: dict, folds: dict, report: dict) -> dict:
    """Every value the figures draw, recomputed from the cells and compared with fold_level.csv
    within the tolerance, and each mean with analysis.txt as it prints it."""
    bad, vals = [], {}
    for ep in D.EVALUATION_EPOCHS:
        for n, combo in CONTRASTS.items():
            for m in MEASURES if ep == D.PRIMARY_EPOCH else ("miou",):
                ref = folds.get((ep, n, m))
                if ref is None:
                    bad.append(f"{n} {m} epoch {ep}: not in fold_level.csv")
                    continue
                fv = {}
                for f in D.FOLDS:
                    v = fold_value(cells, quarters, f, combo, m, ep)
                    r = ref["folds"][f]
                    if v is None or r is None or abs(v - r) > TOLERANCE:
                        bad.append(f"{n} {m} {f} epoch {ep}: {v} recomputed, {r} in "
                                   f"fold_level.csv")
                    fv[f] = r
                if any(v is None for v in fv.values()):
                    continue
                mean = sum(fv[f] for f in D.FOLDS) / len(D.FOLDS)
                if ref["mean"] is None or abs(mean - ref["mean"]) > TOLERANCE:
                    bad.append(f"{n} {m} epoch {ep}: mean {mean}, fold_level.csv {ref['mean']}")
                printed = report.get((ep, n, m))
                if (ep == D.PRIMARY_EPOCH or n in OVER_TRAINING) and printed != fmt(mean):
                    bad.append(f"{n} {m} epoch {ep}: {fmt(mean)}, analysis.txt {printed}")
                vals[(ep, n, m)] = {"folds": fv, "mean": mean}
    if bad:
        raise CheckFailed("; ".join(bad[:20]))
    return vals


# figure 1's frame

def read_frame(store: Path, manifest: Path, cube: str, day: str) -> tuple:
    """A store file, its bytes checked against the committed manifest before they are read."""
    rel = f"frames/{cube}_{day}.npz"
    listed = {}
    for line in manifest.read_text().splitlines():
        h, n = line.split("  ", 1)
        listed[n] = h
    raw = (store / rel).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if listed.get(rel) != sha:
        raise CheckFailed(f"{rel}: SHA-256 {sha}, frames.sha256 lists {listed.get(rel)}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}, rel, sha


def frame_facts(arrays: dict, cube: str, day: str, quarter: str, windows: list,
                audit: dict) -> dict:
    """The quarter's pixels whose composite comes from the 30 days, against windows.csv; every
    pixel covered; and the year of every acquisition the frame's composite used, from the build
    audit, one year for the notice."""
    h = arrays["window"].shape[0] // 2
    r0, c0 = {"NW": (0, 0), "NE": (0, h), "SW": (h, 0), "SE": (h, h)}[quarter]
    sl = (slice(r0, r0 + h), slice(c0, c0 + h))
    win, mask = arrays["window"][sl], arrays["mask"][sl]
    rows = [r for r in windows if (r["cube"], r["map_date"], r["window_days"], r["quarter"]) ==
            (cube, day, "30", quarter)]
    bad = []
    if len(rows) != 1:
        bad.append(f"windows.csv: {len(rows)} rows for {cube} {day} 30 days {quarter}")
    else:
        n30, n = int(rows[0]["n_clear_strict"]), int(rows[0]["n_pixels"])
        if int((win == 30).sum()) != n30 or win.size != n:
            bad.append(f"{cube} {day} {quarter}: {int((win == 30).sum())} of {win.size} pixels "
                       f"from 30 days, windows.csv {n30} of {n}")
    if not (mask == 1).all():
        bad.append(f"{cube} {day} {quarter}: {int((mask != 1).sum())} pixels not covered")
    used = ((audit.get("frames") or {}).get(f"{cube} {day}") or {}).get("used") or []
    years = sorted({i.split("_")[2][:4] for i in used})
    if len(years) != 1:
        bad.append(f"{cube} {day}: acquisitions' years {years}")
    if bad:
        raise CheckFailed("; ".join(bad))
    return {"slice": sl, "n30": int((win == 30).sum()), "n": int(win.size),
            "windows": sorted(int(x) for x in np.unique(win)), "year": years[0],
            "items": len(used)}


# drawing

def stretch(rgb: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    a = (rgb.astype(np.float64) - lo[:, None, None]) / np.maximum(hi - lo, 1e-9)[:, None, None]
    return (np.clip(a, 0, 1) ** 0.75).transpose(1, 2, 0)


def limits(rgb: np.ndarray) -> tuple:
    return (np.array([np.percentile(rgb[i], 1) for i in range(rgb.shape[0])]),
            np.array([np.percentile(rgb[i], 99) for i in range(rgb.shape[0])]))


def footer(fig, text: str, room: float) -> None:
    fig.text(0.5, 0.01, text, ha="center", va="bottom", fontsize=6.5, color="#555555", wrap=True)
    fig.get_layout_engine().set(rect=(0, room, 1, 1 - room))


def figure_inputs(path, arrays, facts, printed) -> None:
    sl = facts["slice"]
    sr = arrays["sr"][:, sl[0], sl[1]].astype(np.float64) / D.SR_SCALE
    fusion = sr[list(FUSION_RGB)]
    averaged = arrays["averaged"][:, sl[0], sl[1]].astype(np.float64)[list(FUSION_RGB)]
    comp = arrays["composite"][:, sl[0], sl[1]].astype(np.float64)
    true, swir = comp[list(TRUE_COLOR)], comp[list(SWIR_COLOR)]
    lo, hi = limits(fusion)
    panels = [(stretch(fusion, lo, hi), "(a) Fusion, 3 m"),
              (stretch(averaged, lo, hi), "(b) Fusion averaged to 10 m"),
              (stretch(true, *limits(true)), "(c) Sentinel-2, red, green, blue"),
              (stretch(swir, *limits(swir)), "(d) Sentinel-2, short-wave infrared,\n"
                                             "narrow near-infrared, red")]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.3), layout="constrained")
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, interpolation="none")
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
    footer(fig, (f"{printed['frame']}, the near-infrared post's example. (b) is (a) averaged over "
                 "each 10 m pixel of Sentinel-2's grid. (c) and (d): each pixel the median of "
                 "Sentinel-2's views classified as clear in the 30 days before the map date "
                 f"({printed['covered_30']} of this quarter's pixels), or else in the 60 days; "
                 "(d)'s first two bands have 20 m pixels. (a) and (b) share one stretch, (c) "
                 "and (d) each have their own. Every model starts from the benchmark's Fusion "
                 "image, at 3 m or averaged, gap-filled pixels included."
                 f"\n{ATTRIB}\nContains modified Copernicus Sentinel data {printed['year']}"),
           room=0.24)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def rows_panel(ax, names, vals, printed, span) -> None:
    ep = D.PRIMARY_EPOCH
    lo, hi = span
    for y, n in enumerate(names):
        v = vals[(ep, n, "miou")]
        hue = HUE[SIZE_OF[n]]
        ax.scatter([v["folds"][f] for f in D.FOLDS], np.full(len(D.FOLDS), y), s=24,
                   facecolor="white", edgecolor=hue, lw=1.1, zorder=3)
        ax.plot([v["mean"], v["mean"]], [y - 0.28, y + 0.28], color=hue, lw=2.4, zorder=4)
        ax.text(hi - 0.008, y, public(printed[n]), va="center", ha="left", fontsize=8,
                bbox=LABEL_BOX)
    ax.set_yticks(range(len(names)), [SHOWN[n] for n in names], fontsize=7.5)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.axvline(0, color="#333333", lw=0.8)
    ax.axvline(D.THRESHOLD, color="#333333", lw=0.8, ls="--")
    ax.set_xlim(lo, hi)
    ax.set_xlabel(f"ΔmIoU, epoch {ep}")


def figure_contrasts(path, vals, printed) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1]})
    shown = [x for n in TRADE + REST
             for x in vals[(D.PRIMARY_EPOCH, n, "miou")]["folds"].values()]
    span = (min(min(shown), 0.0) - 0.004, max(max(shown), D.THRESHOLD) + 0.012)
    rows_panel(axes[0], TRADE, vals, printed, span)
    axes[0].set_title("The trade: the third row is the second less the first", fontsize=9)
    rows_panel(axes[1], REST, vals, printed, span)
    axes[1].set_title("The other contrasts", fontsize=9)
    handles = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=6),
               plt.Line2D([], [], color="#555555", lw=2.4),
               plt.Line2D([], [], color="#333333", lw=0.8, ls="--")]
    fig.legend(handles, ["one fold (4)", "mean of the four folds (printed)",
                         f"{public(printed['threshold'])}, practical interest, not "
                         "significance"], loc="outside upper center", ncol=3, frameon=False,
               fontsize=7.5)
    footer(fig, ("Contrasts within each test quarter, averaged over seeds 0, 1 and 2; the 96 "
                 "quarters of a fold weighted equally; the four folds hold out the four quarters "
                 "of every frame in turn. F3 and F10: Fusion at 3 m and averaged to 10 m; S4: "
                 "Sentinel-2's four bands matching Fusion's; S10: those and its six others. "
                 "Blue: at 3 m; orange: at 10 m; gray: across pixel sizes.\n"
                 + ATTRIB), room=0.13)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def figure_classes(path, vals) -> None:
    ep = D.PRIMARY_EPOCH
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained", sharey=True)
    for ax, (title, names) in zip(axes, CLASS_PANELS):
        offs = np.linspace(-0.12, 0.12, len(names)) if len(names) > 1 else [0.0]
        for off, n in zip(offs, names):
            hue = HUE[SIZE_OF[n]]
            for x, c in enumerate(CLASSES):
                v = vals[(ep, n, f"iou:{c}")]
                fv = list(v["folds"].values())
                ax.plot([x + off, x + off], [min(fv), max(fv)], color=hue, lw=1.0)
                ax.scatter([x + off], [v["mean"]], s=26, color=hue, zorder=3)
        ax.axhline(0, color="#333333", lw=0.8)
        for t in (D.THRESHOLD, -D.THRESHOLD):
            ax.axhline(t, color="#333333", lw=0.8, ls="--")
        ax.set_xticks(range(len(CLASSES)), [CLASS_NAMES.get(c, c) for c in CLASSES],
                      fontsize=7.5, rotation=30, ha="right", rotation_mode="anchor")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel(f"ΔIoU, epoch {ep}")
    handles = [plt.Line2D([], [], marker="o", ls="-", color=HUE[k], ms=5)
               for k in ("both", "3 m", "10 m")]
    fig.legend(handles, ["3 m less 10 m", "at 3 m", "at 10 m"], loc="outside upper center",
               ncol=3, frameon=False, fontsize=7.5)
    footer(fig, ("Dots: the mean of the four folds; lines: from the smallest fold value to the "
                 "largest. Dashed: ±0.020, practical interest, not significance.\n" + ATTRIB),
           room=0.13)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def figure_epochs(path, vals, printed) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    eps = list(D.EVALUATION_EPOCHS)
    for off, n in zip((-2.0, 0.0, 2.0), OVER_TRAINING):
        fv = np.array([[vals[(e, n, "miou")]["folds"][f] for f in D.FOLDS] for e in eps])
        x = [e + off for e in eps]
        ax.vlines(x, fv.min(1), fv.max(1), color=LINE_HUE[n], lw=1.2, alpha=0.7)
        ax.plot(x, [vals[(e, n, "miou")]["mean"] for e in eps], color=LINE_HUE[n],
                marker="o", ms=4, label=SHOWN[n].replace("\n", ", "))
    ax.axhline(0, color="#333333", lw=0.8)
    ax.axhline(D.THRESHOLD, color="#333333", lw=0.8, ls="--")
    ax.axvline(D.PRIMARY_EPOCH, color="#999999", lw=0.8, ls=":")
    ax.set_xticks(eps)
    ax.set_xlabel("epoch (120 is the primary, fixed before training)")
    ax.set_ylabel("ΔmIoU")
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(
        lambda v, _: public(f"{v:.3f}") if abs(v) >= 5e-4 else "0.000"))
    fig.legend(frameon=False, fontsize=7, loc="outside upper center", ncol=1)
    footer(fig, ("Dots joined: the mean of the four fold values; vertical lines: from the "
                 "smallest fold value to the largest, set apart slightly at each epoch. Dashed: "
                 f"{public(printed['threshold'])}, practical interest, not significance.\n"
                 f"{ATTRIB}"), room=0.14)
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


def relative(p) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(D.REPO)) if p.is_relative_to(D.REPO) else p.name


def render(runs: Path = D.RUNS, windows: Path = D.REFERENCES["windows"], store: Path = D.STORE,
           out: Path = FIGURES, captions: dict = None, use_git: bool = True, replace=False,
           frame: tuple = FRAME, places=None, dates=None, log=print) -> dict:
    runs, out = Path(runs), Path(out)
    captions = CAPTIONS if captions is None else captions
    existing = [n for n in OUTPUTS if (out / n).exists()]
    if existing and not replace:
        raise CheckFailed(f"{existing} already exist; --replace redraws them")
    reads = [runs / n for n in RUN_FILES] + [Path(windows)]
    state = {"commit": None, "clean": None, "git": "not used"}
    if use_git:
        state = git_state()
        if not state["commit"] or state["clean"] is not True:
            raise CheckFailed(f"not a clean git checkout: {state}")
        missing = untracked(reads + list(CODE_FILES))
        if missing:
            raise CheckFailed(f"not committed: {missing}")
    hashes = {relative(p): sha256(p) for p in reads}
    code = {relative(p): sha256(p) for p in CODE_FILES}
    cells = read_cells(runs / "cell_level.csv")
    quarters = quarters_of(cells, places, dates)
    vals = checked_values(cells, quarters, read_fold_level(runs / "fold_level.csv"),
                          read_report((runs / "analysis.txt").read_text()))
    cube, day, quarter = frame
    arrays, fname, fsha = read_frame(Path(store), runs / "frames.sha256", cube, day)
    facts = frame_facts(arrays, cube, day, quarter, read_rows(windows),
                        json.loads((runs / "build_audit.json").read_text()))
    ep = D.PRIMARY_EPOCH
    printed = {n: fmt(vals[(ep, n, "miou")]["mean"]) for n in CONTRASTS}
    printed["threshold"] = f"{D.THRESHOLD:+.3f}"
    printed["frame"] = f"{PLACE.get(cube, cube)}, {day}, {quarter} quarter"
    printed["covered_30"] = pct(facts["n30"], facts["n"])
    printed["year"] = facts["year"]
    if printed != captions:
        diff = sorted(k for k in set(printed) | set(captions) if printed.get(k) != captions.get(k))
        raise CheckFailed("printed values differ from the captions: " + "; ".join(
            f"{k}: {printed.get(k)} against {captions.get(k)}" for k in diff))
    tmp = out / f".drawing-{os.getpid()}"
    tmp.mkdir(parents=True)
    try:
        with mpl.rc_context(STYLE):
            figure_inputs(tmp / FIGS[0], arrays, facts, printed)
            figure_contrasts(tmp / FIGS[1], vals, printed)
            figure_classes(tmp / FIGS[2], vals)
            figure_epochs(tmp / FIGS[3], vals, printed)
        if use_git and git_state() != state:
            raise CheckFailed("the checkout changed during the render")
        if {relative(p): sha256(p) for p in reads} != hashes:
            raise CheckFailed("an input changed during the render")
        record = {"code": {**state, "files": code}, "inputs": hashes,
                  "frame": {"file": fname, "sha256": fsha, "quarter": quarter,
                            "pixels_from_30_days": facts["n30"], "pixels": facts["n"],
                            "windows": facts["windows"], "items_used": facts["items"],
                            "rule": "the near-infrared post's example frame and quarter"},
                  "printed": printed,
                  "outputs": {n: sha256(tmp / n) for n in FIGS},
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
    except CheckFailed as e:
        print(f"stopped: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
