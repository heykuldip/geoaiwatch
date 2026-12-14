"""Second implementations for Post 4's checks, kept apart from the build and the training code.

Nothing here imports the build, the fetch, the count or the training module: each value the build
writes is computed again by other means, at Sentinel-2's own pixels where the build works on
Fusion's grid, with indices in exact fractions of the transforms read to the millimetre from their
decimal digits, where the build uses integer millimetres. The arithmetic of a value is the
plan's, so the two agree exactly.
"""
from __future__ import annotations

import csv
import io
import math
import re
import struct
import zlib
from datetime import date
import xml.etree.ElementTree as ET
from fractions import Fraction

import numpy as np

# the dataset's order of label channels, and the five retained classes in the plan's order
LABEL_CHANNELS = ("impervious", "agriculture", "forest_veg", "wetlands", "soil", "water",
                  "snow_ice")
RETAINED = ("agriculture", "forest_veg", "impervious", "soil", "water")
IGNORE = 255
STRICT = (4, 5, 6)
MM_TOLERANCE = Fraction(1, 10_000)          # metres: 0.1 mm, the plan's tolerance


# indices (R6)

def to_millimetre(v: float) -> Fraction:
    """A transform's value by the rule: the nearest whole millimetre, from the decimal digits
    of the float's shortest representation, in exact fractions; one further than 0.1 mm from a
    millimetre stops. The stored transforms carry rounding error (Renshou's x origin is
    418618.4999999923), which taken exactly would move every centre that lies on an edge."""
    q = Fraction(round(Fraction(repr(float(v))) * 1000), 1000)
    if abs(Fraction(float(v)) - q) > MM_TOLERANCE:
        raise ValueError(f"{v!r} m is not within 0.1 mm of a whole millimetre")
    return q


def oracle_indices(origin: float, step: float, n: int, cell_origin: float, cell: float,
                   axis: str) -> np.ndarray:
    """For each of n Fusion columns (axis 'x') or rows ('y'), the index of the cell of a grid of
    pixel size cell whose first edge is cell_origin, that holds the Fusion pixel's centre; in exact
    fractions of the transforms' values read to the millimetre, a centre on an edge taking the cell
    east or south."""
    o, s, co, c = (to_millimetre(v) for v in (origin, step, cell_origin, cell))
    out = np.empty(n, np.int64)
    for i in range(n):
        centre = o + (2 * i + 1) * s / 2
        out[i] = math.floor((centre - co) / c) if axis == "x" else math.floor((co - centre) / c)
    return out


def on_edges(origin: float, step: float, n: int, cell_origin: float, cell: float) -> int:
    """How many of n Fusion centres lie exactly on an edge of the cell grid, the transforms' values
    read to the millimetre."""
    o, s, co, c = (to_millimetre(v) for v in (origin, step, cell_origin, cell))
    return sum(((o + (2 * i + 1) * s / 2 - co) / c).denominator == 1 for i in range(n))


def place(native: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Native values on Fusion's grid, by the indices of each Fusion row and column."""
    return native[np.ix_(rows, cols)]


# metadata, parsed again (R5)

def metadata_values(raw: bytes) -> tuple:
    """Each band's offset by its name (B02 ...) and the quantification value, from the metadata's
    own lists."""
    root = ET.fromstring(raw)
    ids, offsets, quant = {}, {}, []
    for e in root.iter():
        tag = e.tag.split("}")[-1]
        if tag == "Spectral_Information":
            phys = e.get("physicalBand", "")
            m = re.fullmatch(r"B(\d+)(A?)", phys)
            ids[e.get("bandId")] = f"B{int(m.group(1)):02d}" if not m.group(2) else phys
        elif tag == "BOA_QUANTIFICATION_VALUE":
            quant.append(float(e.text))
    for e in root.iter():
        if e.tag.split("}")[-1] == "BOA_ADD_OFFSET":
            name = ids[e.get("band_id")]
            if name in offsets:
                raise ValueError(f"{name}'s offset given twice")
            offsets[name] = float(e.text)
    if len(quant) != 1:
        raise ValueError(f"{len(quant)} quantification values")
    return offsets, quant[0]


# the composite at Sentinel-2's own pixels (R4, R5)

def windows_of(ages: np.ndarray, clear: np.ndarray, windows=(30, 60, 90)) -> np.ndarray:
    """Each cell's window: the first n whose items (age <= n days) hold a clear view of it, else
    0. clear is items x cells, ages one per item."""
    out = np.zeros(clear.shape[1:], np.int16)
    for n in reversed(windows):
        has = clear[ages <= n].any(axis=0) if (ages <= n).any() else np.zeros(out.shape, bool)
        out = np.where(has, n, out)
    return out


def median_of_views(values: np.ndarray, views: np.ndarray) -> np.ndarray:
    """The median over the items axis of values where views is true, the mean of the middle two
    for an even number, in float64; 0 where there is no view."""
    k = views.sum(axis=0)
    v = np.where(views, values, np.inf)
    s = np.sort(v, axis=0)
    lo = np.take_along_axis(s, np.maximum((k - 1) // 2, 0)[None], 0)[0]
    hi = np.take_along_axis(s, np.maximum(k // 2, 0)[None], 0)[0]
    return np.where(k > 0, (lo + hi) / 2, 0.0)


def composite_native(scl: list, scl_origin: tuple, bands: dict, band_origins: dict,
                     ages: list, offsets: list, quants: list, sizes: dict) -> dict:
    """The composite of each band at its own pixels, from one frame's items.

    scl: per item, its classification window (one grid for the frame's items); bands[b]: per
    item, the band's window; *_origin: (x0, y0) of each grid; ages: days before the map date;
    offsets[i][b], quants[i]: the item's metadata. Returns, per band, (values float64, n views,
    window) at the band's pixels, and the classification grid's windows."""
    ages = np.asarray(ages)
    clear = np.isin(np.stack(scl), STRICT)
    win20 = windows_of(ages, clear)
    in_win = clear & (ages[:, None, None] <= np.where(win20 > 0, win20, -1)[None])
    out = {}
    for b, arrs in bands.items():
        if sizes[b] == 20:
            if band_origins[b] != scl_origin:
                raise ValueError(f"{b}'s grid isn't the classification grid")
            views = in_win
            win = win20
        else:
            h, w = arrs[0].shape
            x0, y0 = band_origins[b]
            sx, sy = scl_origin
            r20 = np.array([math.floor((Fraction(sy) - (Fraction(y0) - Fraction(10 * r + 5))) / 20)
                            for r in range(h)])
            c20 = np.array([math.floor((Fraction(x0) + Fraction(10 * c + 5) - Fraction(sx)) / 20)
                            for c in range(w)])
            views = in_win[:, r20][:, :, c20]
            win = win20[np.ix_(r20, c20)]
        dn = np.stack(arrs).astype(np.float64)
        off = np.array([o[b] for o in offsets])[:, None, None]
        q = np.asarray(quants, np.float64)[:, None, None]
        refl = (dn + off) / q
        # amendment 2: a DN of 0 is no data for this band, left out of its median; the views,
        # their number and the windows stay the classification's
        out[b] = (median_of_views(refl, views & (dn != 0)), views.sum(axis=0), win)
    return out


# the averaged image (R6)

def averaged(codes: np.ndarray, rows: np.ndarray, cols: np.ndarray, shape: tuple) -> np.ndarray:
    """Per band of PF-SR codes (bands x rows x cols), each Fusion pixel's value: the integer sum
    of its 10 m cell's codes divided by 10,000 times their number, in float64, then float32."""
    sums = np.zeros((codes.shape[0],) + shape, np.int64)
    n = np.zeros(shape, np.int64)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    np.add.at(n, (rr, cc), 1)
    for k in range(codes.shape[0]):
        np.add.at(sums[k], (rr, cc), codes[k].astype(np.int64))
    with np.errstate(invalid="ignore"):              # cells with no Fusion centre aren't read
        mean = sums / (n * 10_000)
    return mean[:, rr, cc].astype(np.float32), n


# labels (R1) and boundary flags (R9)

def decode_label(raw: np.ndarray) -> np.ndarray:
    """A seven-channel label (channels x rows x cols, 0 or 255) to the retained classes, 0 to 4
    in the plan's order, and IGNORE where no one channel is 255 or the class isn't retained."""
    hot = raw == 255
    one = hot.sum(axis=0) == 1
    out = np.full(raw.shape[1:], IGNORE, np.uint8)
    for k, name in enumerate(RETAINED):
        out[one & hot[LABEL_CHANNELS.index(name)]] = k
    return out


def boundary_flags(label: np.ndarray, half: int = 3) -> np.ndarray:
    """1 for a retained pixel with a pixel of another retained class in its (2 half + 1) square,
    cut at the frame's edge; 0 for other retained pixels; IGNORE elsewhere. By shifted
    comparisons of each class's presence."""
    h, w = label.shape
    near = np.zeros((len(RETAINED), h, w), bool)
    for k in range(len(RETAINED)):
        cls = label == k
        acc = np.zeros((h, w), bool)
        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                src = cls[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
                acc[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)] |= src
        near[k] = acc
    out = np.full((h, w), IGNORE, np.uint8)
    kept = label != IGNORE
    own = np.where(kept, label, 0)
    others = near.sum(axis=0) - np.take_along_axis(near, own[None].astype(np.int64), 0)[0]
    out[kept] = (others[kept] > 0).astype(np.uint8)
    return out


def halves(stats: list) -> list:
    """stats: per test quarter of one fold, (place index, map date, boundary pixels, labelled
    pixels, key). Returns the keys ranked by boundary share, largest first, as exact fractions,
    a tie going to the earlier place and then the earlier date; the first half is the more
    heterogeneous."""
    order = sorted(stats, key=lambda s: (-Fraction(s[2], s[3]), s[0], s[1]))
    return [s[4] for s in order]


# confusion counts (R13)

def confusion(pred: np.ndarray, true: np.ndarray, n: int = len(RETAINED)) -> np.ndarray:
    """Rows true, columns predicted, over pixels whose true class isn't IGNORE."""
    keep = true != IGNORE
    t = true[keep].astype(np.int64)
    p = pred[keep].astype(np.int64)
    m = np.zeros((n, n), np.int64)
    for i in range(n):
        m[i] = np.bincount(p[t == i], minlength=n)[:n]
    return m


# window lists (R3) and the sampled audit (R4)

def window_items(items: list, map_date: str, n: int) -> list:
    """items: (day, platform, item ID), days as YYYY-MM-DD. The IDs of the items with
    map date - n <= day < map date, by day and then platform."""
    end = date(*(int(v) for v in map_date.split("-"))).toordinal()
    keep = [(day, plat, iid) for day, plat, iid in items
            if end - n <= date(*(int(v) for v in day.split("-"))).toordinal() < end]
    return [iid for _, _, iid in sorted(keep)]


def audit_pixel(fusion: tuple, i: int, j: int, items: list, windows=(30, 60, 90)) -> dict:
    """R4 for one Fusion pixel (row i, column j), from the stored classification windows and band
    windows alone, the transforms read to the millimetre. fusion: (x0, y0, step) of Fusion's
    grid. items: per item of the frame's 90 days, in order, a dict with id, age, scl (array, x0,
    y0) and bands {name: (array, x0, y0, pixel)}. Returns the window, the ordered view IDs and
    each view's DN by band."""
    x0, y0, s = (to_millimetre(v) for v in fusion)
    x = x0 + (2 * j + 1) * s / 2
    y = y0 - (2 * i + 1) * s / 2

    def at(grid):
        arr, gx, gy, px = grid
        r = math.floor((to_millimetre(gy) - y) / px)
        c = math.floor((x - to_millimetre(gx)) / px)
        return int(arr[r, c])

    clear = [it for it in items if at(it["scl"] + (20,)) in STRICT]
    window = next((n for n in windows if any(it["age"] <= n for it in clear)), 0)
    views = [it for it in clear if window and it["age"] <= window]
    names = list(views[0]["bands"]) if views else []
    return {"window": window, "ids": [it["id"] for it in views], "n": len(views),
            "by_window": {n: [it["id"] for it in clear if it["age"] <= n] for n in windows},
            "dn": {b: [at(it["bands"][b]) for it in views] for b in names}}


# the training's geometry, draws, normalization and batches (R10, R11)

# the network's 15 channels, in the plan's order, and PF-SR's bands as stored
CHANNELS = ("fusion_red", "fusion_green", "fusion_blue", "fusion_nir", "B04", "B03", "B02",
            "B8A", "mask", "B05", "B06", "B07", "B08", "B11", "B12")
FUSION_ON_DISK = ("blue", "green", "red", "nir")
SIZES = ("3 m", "averaged")


def training_squares(fold: str, half: int, recess: int) -> list:
    """The fold's three training squares, (row0, row1, col0, col1) with exclusive ends, in the
    order NW, NE, SW, SE: each quarter other than the held-out one, its sides on the tile's
    central lines moved recess pixels away from them."""
    out = []
    for name, top, left in (("NW", 0, 0), ("NE", 0, half), ("SW", half, 0),
                            ("SE", half, half)):
        if name == fold:
            continue
        r = [top, top + half]
        c = [left, left + half]
        r[0] += recess if r[0] == half else 0
        r[1] -= recess if r[1] == half else 0
        c[0] += recess if c[0] == half else 0
        c[1] -= recess if c[1] == half else 0
        out.append((r[0], r[1], c[0], c[1]))
    return out


def training_mask(fold: str, half: int, recess: int) -> np.ndarray:
    m = np.zeros((2 * half, 2 * half), bool)
    for r0, r1, c0, c1 in training_squares(fold, half, recess):
        m[r0:r1, c0:c1] = True
    return m


def crop_ranges(squares: list, crop: int) -> list:
    """Per training square, the first and last row and column a crop's top-left corner can take
    with the crop wholly inside it."""
    return [(r0, r1 - crop, c0, c1 - crop) for r0, r1, c0, c1 in squares]


def epoch_order(seed: int, epoch: int, n: int) -> list:
    return [int(v) for v in np.random.default_rng((seed, epoch)).permutation(n)]


def item_draws(seed: int, epoch: int, item: int, squares: list, crop: int) -> tuple:
    """An item's square, row, column, horizontal flip, vertical flip and rotation, drawn in that
    order from the generator seeded by the seed, the epoch and the item."""
    g = np.random.default_rng((seed, epoch, item))
    r0, r1, c0, c1 = squares[int(g.integers(0, len(squares)))]
    row = int(g.integers(r0, r1 - crop + 1))
    col = int(g.integers(c0, c1 - crop + 1))
    return row, col, bool(g.random() < 0.5), bool(g.random() < 0.5), int(g.integers(0, 4))


def channel(arrays: dict, name: str, size: str, rows=slice(None), cols=slice(None)) -> np.ndarray:
    """One channel of a stored frame, unnormalized, float32: Fusion's band from PF-SR's codes
    divided by 10,000 in float32 (3 m) or from the averaged image, by name; the composite's band
    by name; the mask as 0 and 1."""
    if name == "mask":
        return arrays["mask"][rows, cols].astype(np.float32)
    if name.startswith("fusion_"):
        band = FUSION_ON_DISK.index(name.split("_", 1)[1])
        if size == "3 m":
            return arrays["sr"][band, rows, cols].astype(np.float32) / np.float32(10_000)
        return arrays["averaged"][band, rows, cols]
    names = [str(b) for b in arrays["composite_bands"]]
    return arrays["composite"][names.index(name), rows, cols]


def statistics(frames: list, train: np.ndarray) -> dict:
    """Per pixel size and channel, the mean and standard deviation (divisor n) in float64 by two
    passes, and the support: Fusion's bands over every training pixel of every frame, a
    composite band over the training pixels whose mask is 1. The mask isn't normalized: mean 0,
    standard deviation 1, support 0."""
    out = {}
    for size in SIZES:
        mean, std, support = [], [], []
        for name in CHANNELS:
            if name == "mask":
                mean.append(0.0)
                std.append(1.0)
                support.append(0)
                continue
            if name.startswith("fusion_"):
                values = [channel(a, name, size)[train] for a in frames]
            else:
                values = [channel(a, name, size)[train & (a["mask"] == 1)] for a in frames]
            v = np.concatenate(values).astype(np.float64)
            n = v.size
            m = float(np.add.reduce(v) / n) if n else math.nan
            s = math.sqrt(float(np.add.reduce((v - m) * (v - m)) / n)) if n else math.nan
            mean.append(m)
            std.append(s)
            support.append(n)
        out[size] = {"mean": mean, "std": std, "support": support}
    return out


def normalized(arrays: dict, size: str, mean, std, rows=slice(None),
               cols=slice(None)) -> np.ndarray:
    """The 15 channels of a window at one pixel size, normalized with the float32 statistics
    given: (x - mean) / std in float32; the mask as 0 and 1; a composite band 0 where the mask
    is 0."""
    mk = arrays["mask"][rows, cols]
    out = np.empty((len(CHANNELS),) + mk.shape, np.float32)
    for c, name in enumerate(CHANNELS):
        x = channel(arrays, name, size, rows, cols)
        if name == "mask":
            out[c] = x
            continue
        v = (x - np.float32(mean[c])) / np.float32(std[c])
        out[c] = v if name.startswith("fusion_") else np.where(mk == 1, v, np.float32(0))
    return out


def turned(a: np.ndarray, hflip: bool, vflip: bool, k: int) -> np.ndarray:
    """a (..., rows, columns): columns reversed, then rows, then k quarter turns from rows
    towards columns, out[i, j] = a[j, W - 1 - i] for each."""
    if hflip:
        a = a[..., :, ::-1]
    if vflip:
        a = a[..., ::-1, :]
    for _ in range(k):
        a = np.swapaxes(a, -1, -2)[..., ::-1, :]
    return np.ascontiguousarray(a)


def rebuild_batch(frames: list, items: list, seed: int, epoch: int, squares: list, crop: int,
                  crops_per_frame: int, stats: dict, train: np.ndarray) -> dict:
    """A batch built a second time from the store's arrays: each item's frame (item //
    crops_per_frame), its draws, both 15-channel inputs normalized with the float32 statistics
    used, and its targets, the label outside the training squares ignored; every crop checked to
    lie inside a training square."""
    x = {size: [] for size in SIZES}
    y, draws, outside = [], [], []
    for item in items:
        a = frames[item // crops_per_frame]
        row, col, hf, vf, k = item_draws(seed, epoch, item, squares, crop)
        rows, cols = slice(row, row + crop), slice(col, col + crop)
        if not train[rows, cols].all():
            outside.append(item)
        for size in SIZES:
            x[size].append(turned(normalized(a, size, stats[size][0], stats[size][1], rows,
                                             cols), hf, vf, k))
        lab = np.where(train[rows, cols], a["label"][rows, cols], IGNORE).astype(np.int64)
        y.append(turned(lab, hf, vf, k))
        draws.append((int(item), row, col, hf, vf, k))
    return {"3 m": np.stack(x["3 m"]), "averaged": np.stack(x["averaged"]), "y": np.stack(y),
            "draws": draws, "outside": outside}


def rebuild_frame(arrays: dict, stats: dict) -> dict:
    """A whole frame's two 15-channel inputs, as the scoring passes give them."""
    return {size: normalized(arrays, size, stats[size][0], stats[size][1]) for size in SIZES}


# the scores, counted again (R13)

def quarter_confusions(pred: np.ndarray, label: np.ndarray, flags: np.ndarray) -> dict:
    """One held-out quarter's confusion matrices, rows true and columns predicted: of its
    labelled pixels, of its boundary pixels (flag 1) and of its interior pixels (flag 0)."""
    return {"quarter": confusion(pred, label),
            "boundary": confusion(pred, np.where(flags == 1, label, IGNORE)),
            "interior": confusion(pred, np.where(flags == 0, label, IGNORE))}


# GeoTIFF bytes, decoded without the build's reader (R2, R4, R5)

_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 6: ("b", 1), 7: ("B", 1),
          8: ("h", 2), 9: ("i", 4), 11: ("f", 4), 12: ("d", 8), 16: ("Q", 8)}


def _tags(raw: bytes) -> tuple:
    order = {b"II": "<", b"MM": ">"}.get(raw[:2])
    if order is None or struct.unpack(order + "H", raw[2:4])[0] != 42:
        raise ValueError("not a classic TIFF")
    off = struct.unpack(order + "I", raw[4:8])[0]
    n = struct.unpack(order + "H", raw[off:off + 2])[0]
    tags = {}
    for k in range(n):
        e = off + 2 + 12 * k
        tag, typ, cnt = struct.unpack(order + "HHI", raw[e:e + 8])
        fmt, size = _TYPES[typ]
        where = e + 8 if size * cnt <= 4 else struct.unpack(order + "I", raw[e + 8:e + 12])[0]
        data = raw[where:where + size * cnt]
        tags[tag] = data.rstrip(b"\0").decode("latin-1") if typ == 2 else \
            struct.unpack(order + fmt * cnt, data)
    return order, tags


def read_tiff(raw: bytes) -> dict:
    """A GeoTIFF's bands (bands x rows x columns), its origin and pixel size from the GeoTIFF
    tags, and each band's GDAL metadata items, decoded with struct, zlib and numpy alone: strips
    or tiles, chunky or planar, no compression or deflate, no predictor or the horizontal one."""
    order, t = _tags(raw)
    w, h = t[256][0], t[257][0]
    spp = t.get(277, (1,))[0]
    bits = set(t[258])
    if len(bits) != 1:
        raise ValueError(f"mixed sample sizes {t[258]}")
    fmt = {1: "u", 2: "i", 3: "f"}[t.get(339, (1,))[0]]
    dtype = np.dtype(f"{order}{fmt}{bits.pop() // 8}")
    comp, pred, planar = t.get(259, (1,))[0], t.get(317, (1,))[0], t.get(284, (1,))[0]
    if comp not in (1, 8, 32946) or pred not in (1, 2):
        raise ValueError(f"compression {comp} or predictor {pred} not read here")
    tiled = 322 in t
    bw, bh = (t[322][0], t[323][0]) if tiled else (w, t.get(278, (h,))[0])
    offs, cnts = (t[324], t[325]) if tiled else (t[273], t[279])
    per = spp if planar == 1 else 1
    across, down = -(-w // bw), -(-h // bh)
    out = np.zeros((spp, down * bh, across * bw), dtype)
    for k, (o, c) in enumerate(zip(offs, cnts)):
        data = raw[o:o + c]
        data = zlib.decompress(data) if comp != 1 else data
        plane, k2 = divmod(k, across * down)
        r, col = divmod(k2, across)
        rows = len(data) // (bw * per * dtype.itemsize)
        block = np.frombuffer(data[:rows * bw * per * dtype.itemsize], dtype).reshape(
            rows, bw, per)
        if pred == 2:
            block = np.cumsum(block, axis=1, dtype=dtype)
        bands = slice(None) if planar == 1 else slice(plane, plane + 1)
        out[bands, r * bh:r * bh + rows, col * bw:(col + 1) * bw] = np.moveaxis(block, 2, 0)
    sx, sy = t[33550][0], t[33550][1]
    i, j, x, y = t[33922][0], t[33922][1], t[33922][3], t[33922][4]
    meta = {}
    if 42112 in t:
        for item in ET.fromstring(t[42112]).iter("Item"):
            if item.get("sample") is not None:
                meta.setdefault(int(item.get("sample")), {})[item.get("name")] = item.text
    return {"bands": out[:, :h, :w], "x0": x - i * sx, "y0": y + j * sy, "px": (sx, sy),
            "meta": [meta.get(b, {}) for b in range(spp)]}


# the kept items, selected again from items.csv (R2)

def tile_epsg(tile: str):
    m = re.fullmatch(r"(\d{2})([C-HJ-NP-X])[A-HJ-NP-Z]{2}", tile or "")
    if m is None:
        return None
    return (32600 if m.group(2) >= "N" else 32700) + int(m.group(1))


def kept_items(raw: bytes, cube: str, epsg: int, first: str, last: str) -> list:
    """From items.csv's bytes, the place's kept items as (day, platform, item ID), by day and
    platform: among items without an error, on a tile of the place's own UTM zone and within the
    dates, one per platform and day: of those whose footprint holds the window (all, if none
    does), the first tile by ID, then the latest processing time and the last item ID."""
    groups = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        if r["cube"] != cube or r["error"] or tile_epsg(r["tile"]) != epsg or \
                not first <= r["day"] <= last:
            continue
        groups.setdefault((r["platform"], r["day"]), []).append(r)
    out = []
    for (plat, day), rs in groups.items():
        pool = [r for r in rs if r["holds_window"] == "True"] or rs
        tile = min(r["tile"] for r in pool)
        best = sorted((r for r in pool if r["tile"] == tile),
                      key=lambda r: (r["processed"], r["item_id"]))[-1]
        out.append((day, plat, best["item_id"]))
    return sorted(out)


# one frame's composite, from the stored bytes (R4, R5, R6)

def strict_pixels(scl_raw: bytes, fusion: tuple) -> int:
    """The Fusion pixels to which an item's stored classification window, decoded here, gives a
    strict-clear class; fusion is (x0, y0, step, rows, columns). A Fusion centre outside the
    window counts as not clear, as the fetch's has_clear has it."""
    x0, y0, step, h, w = fusion
    r = read_tiff(scl_raw)
    a = r["bands"][0]
    rows = oracle_indices(y0, -step, h, r["y0"], r["px"][1], "y")
    cols = oracle_indices(x0, step, w, r["x0"], r["px"][0], "x")
    ri = (rows >= 0) & (rows < a.shape[0])
    ci = (cols >= 0) & (cols < a.shape[1])
    vals = a[np.ix_(np.clip(rows, 0, a.shape[0] - 1), np.clip(cols, 0, a.shape[1] - 1))]
    return int((np.isin(vals, STRICT) & np.logical_and.outer(ri, ci)).sum())


def frame_check(items: list, map_date: str, fusion: tuple, scl_raw: dict, band_raw: dict,
                meta_raw: dict, names: tuple, sizes: dict, windows=(30, 60, 90)) -> dict:
    """The frame's composite, views, windows and mask on Fusion's grid, from the stored files'
    bytes alone: items, (day, platform, item ID) of the place's kept items; fusion, (x0, y0,
    step, rows, columns); scl_raw, each item's classification window; band_raw, a read item's
    10 m and 20 m files ({'10m': bytes, '20m': bytes}); meta_raw, its metadata. An unread item
    with a strict-clear Fusion pixel is listed in problems."""
    x0, y0, step, h, w = fusion
    end = date(*(int(v) for v in map_date.split("-"))).toordinal()
    day = {iid: d for d, _, iid in items}
    ids = window_items(items, map_date, max(windows))
    out = {"items": [], "problems": [], "indices": {}}
    scl = {}
    for iid in ids:
        r = read_tiff(scl_raw[iid])
        rows = oracle_indices(y0, -step, h, r["y0"], r["px"][1], "y")
        cols = oracle_indices(x0, step, w, r["x0"], r["px"][0], "x")
        out["indices"][("scl", r["x0"], r["y0"])] = (rows, cols)
        scl[iid] = (r, rows, cols)
        strict = np.isin(place(r["bands"][0], rows, cols), STRICT)
        if iid not in band_raw and strict.any():
            out["problems"].append(f"{iid}: unread but strict clear at {int(strict.sum())} pixels")
    read = [iid for iid in ids if iid in band_raw]
    comp = np.zeros((len(names), h, w), np.float32)
    nviews = np.zeros((h, w), np.int64)
    win = np.zeros((h, w), np.int64)
    used = []
    if read:
        origins = {(scl[i][0]["x0"], scl[i][0]["y0"]) for i in read}
        if len(origins) != 1:
            raise ValueError("the read items' classification windows aren't on one grid")
        bands, borig = {b: [] for b in names}, {}
        offsets, quants, ages = [], [], []
        for iid in read:
            off, q = metadata_values(meta_raw[iid])
            offsets.append(off)
            quants.append(q)
            ages.append(end - date(*(int(v) for v in day[iid].split("-"))).toordinal())
            item = {"id": iid, "age": ages[-1], "scl": (scl[iid][0]["bands"][0],
                                                        scl[iid][0]["x0"], scl[iid][0]["y0"]),
                    "bands": {}}
            for size in ("10m", "20m"):
                r = read_tiff(band_raw[iid][size])
                for k, m in enumerate(r["meta"]):
                    b = m.get("BAND")
                    if b not in names or sizes[b] != r["px"][0] or b in item["bands"]:
                        raise ValueError(f"{iid} {size}: band {b} isn't expected here")
                    bands[b].append(r["bands"][k])
                    org = (r["x0"], r["y0"])
                    if borig.setdefault(b, org) != org:
                        raise ValueError(f"{b}'s windows differ between items")
                    item["bands"][b] = (r["bands"][k], r["x0"], r["y0"], sizes[b])
            if set(item["bands"]) != set(names):
                raise ValueError(f"{iid}: bands {sorted(item['bands'])}")
            out["items"].append(item)
        native = composite_native([scl[i][0]["bands"][0] for i in read], origins.pop(),
                                  bands, borig, ages, offsets, quants, sizes)
        for k, b in enumerate(names):
            rows = oracle_indices(y0, -step, h, borig[b][1], sizes[b], "y")
            cols = oracle_indices(x0, step, w, borig[b][0], sizes[b], "x")
            out["indices"][(b, borig[b][0], borig[b][1])] = (rows, cols)
            values, n, wn = native[b]
            comp[k] = place(values, rows, cols).astype(np.float32)
            if sizes[b] == 20:
                nviews, win = place(n, rows, cols), place(wn, rows, cols)
        for it in out["items"]:
            r, rows, cols = scl[it["id"]]
            clear = np.isin(place(r["bands"][0], rows, cols), STRICT)
            if (clear & (win > 0) & (it["age"] <= np.where(win > 0, win, -1))).any():
                used.append(it["id"])
    for it_id in ids:
        if it_id not in band_raw:
            r = scl[it_id][0]
            out["items"].append({"id": it_id, "age": end - date(
                *(int(v) for v in day[it_id].split("-"))).toordinal(),
                "scl": (r["bands"][0], r["x0"], r["y0"]), "bands": None})
    order = {iid: k for k, iid in enumerate(ids)}
    out["items"].sort(key=lambda it: order[it["id"]])
    out.update(comp=comp, nviews=nviews, window=win, mask=(win > 0).astype(np.uint8),
               used=used, ids90=ids)
    return out


# boundary counts and halves (R9)

QUARTERS = {"NW": (0, 0), "NE": (0, 1), "SW": (1, 0), "SE": (1, 1)}


def quarter_counts(label: np.ndarray, flags: np.ndarray) -> dict:
    """Per quarter, the boundary and interior pixels of each retained class."""
    half = label.shape[0] // 2
    out = {}
    for q, (i, j) in QUARTERS.items():
        ql = label[i * half:(i + 1) * half, j * half:(j + 1) * half]
        qf = flags[i * half:(i + 1) * half, j * half:(j + 1) * half]
        out[q] = ([int(((ql == k) & (qf == 1)).sum()) for k in range(len(RETAINED))],
                  [int(((ql == k) & (qf == 0)).sum()) for k in range(len(RETAINED))])
    return out


# the recount, at the held-out quarter's own coordinates (R13)

def recount(pred: np.ndarray, label: np.ndarray, flags: np.ndarray, fold: str) -> dict:
    """The held-out quarter's three confusion matrices from the whole frame's predicted classes,
    labels and flags, the quarter located from the fold's name and the frame's size."""
    if pred.shape != label.shape or flags.shape != label.shape or pred.ndim != 2:
        raise ValueError(f"shapes {pred.shape}, {label.shape}, {flags.shape}")
    half = label.shape[0] // 2
    i, j = QUARTERS[fold]
    sl = (slice(i * half, (i + 1) * half), slice(j * half, (j + 1) * half))
    return quarter_confusions(pred[sl], label[sl], flags[sl])
