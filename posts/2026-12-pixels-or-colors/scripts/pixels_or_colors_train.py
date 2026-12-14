"""Train one fold and seed of Post 4's six arms: Fusion's map-date image at 3 m or averaged over
Sentinel-2's 10 m pixels, alone, with the composite's four bands that match Fusion's and its mask,
and with all ten bands and the mask.

    python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_train.py --fold NW --seed 0
    python posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_train.py --fold NW --seed 0 \
        --smoke

--synthetic is a smoke run on random frames of the real size, for time and memory.

The arms are six models from one start, each with its own optimizer, trained on the same batches:
each batch is built once at both pixel sizes, two 15-channel inputs equal in channels 5 to 15, and
each arm's input is its pixel size's with the channels after its active ones set to 0. The check
module builds every batch a second time from the store's arrays. R10 to R13 run as the run goes,
and R12's and R14's run parts before it. The held-out quarter is scored at each evaluation epoch,
in evaluation mode, with the whole frame as input, and its confusion matrices are counted again
by the check module before the predictions are discarded. A smoke run is capped, written to
runs/smoke/, and records no held-out score.
"""
from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import hashlib
import io
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pixels_or_colors_build as B  # noqa: E402
import pixels_or_colors_check as K  # noqa: E402
import pixels_or_colors_design as D  # noqa: E402

S = B.S
config = S.config
CheckFailed = S.CheckFailed
CODE_FILES = (Path(__file__),) + tuple(B.CODE_FILES)
LAUNCHER = D.POST / "slurm" / "pixels_or_colors_runs.sbatch"
MODELS = D.STORE / "models"
LOCKS = D.STORE / "locks"
N_CHANNELS = len(D.CHANNELS)
MASK = D.CHANNELS.index("mask")
S2_FROM_STORE = tuple(D.BANDS.index(n) for n in D.CHANNELS[4:] if n != "mask")
SIZES = ("3 m", "averaged")
ARRAYS = {"sr": ("int16", 4), "averaged": ("float32", 4), "composite": ("float32", 10),
          "composite_bands": None, "mask": ("uint8", 0), "window": ("uint8", 0),
          "views": ("uint8", 0), "boundary": ("uint8", 0), "label": ("uint8", 0)}
BUILD_RECORDS = ("inputs.sha256", "frames.sha256", "bands.csv", "coverage.csv",
                 "classification_by_class.csv", "boundary.csv", "offsets.csv")
STATS_REL = 1e-12
N_CLASSES = len(D.CLASSES)


@dataclasses.dataclass(frozen=True)
class Layout:
    cubes: tuple
    map_dates: tuple
    tile: int = config.TILE
    half: int = config.HALF

    def keys(self) -> list:
        return [(c, d) for c in self.cubes for d in self.map_dates]

    def names(self) -> list:
        return [f"frames/{c}_{d}.npz" for c, d in self.keys()]

    def quarters(self) -> dict:
        return {q: (r // config.HALF * self.half, c // config.HALF * self.half)
                for q, (r, c) in config.QUADS.items()}


LAYOUT = Layout(tuple(p.cube for p in D.PLACES), tuple(d.isoformat() for d in D.MAP_DATES))


@dataclasses.dataclass(frozen=True)
class Settings:
    recess: int = D.RECESS
    crop: int = D.CROP
    crops_per_frame: int = D.CROPS_PER_FRAME
    batch: int = D.BATCH
    batches_per_epoch: int = D.BATCHES_PER_EPOCH
    epochs: int = D.EPOCHS
    eval_epochs: tuple = D.EVALUATION_EPOCHS
    lr: float = D.LEARNING_RATE
    weight_decay: float = D.WEIGHT_DECAY
    max_frames: int | None = None
    max_batches: int | None = None
    smoke: bool = False


SETTINGS = Settings()


# geometry and draws

def squares(layout: Layout, fold: str, recess: int) -> list:
    """The fold's three training squares, (row0, row1, col0, col1), ends exclusive."""
    h, out = layout.half, []
    for q, (r0, c0) in layout.quarters().items():
        if q == fold:
            continue
        rows = (r0, h - recess) if r0 == 0 else (h + recess, r0 + h)
        cols = (c0, h - recess) if c0 == 0 else (h + recess, c0 + h)
        out.append((*rows, *cols))
    return out


def masks(layout: Layout, fold: str, recess: int) -> tuple:
    train = np.zeros((layout.tile, layout.tile), bool)
    for r0, r1, c0, c1 in squares(layout, fold, recess):
        train[r0:r1, c0:c1] = True
    r, c = layout.quarters()[fold]
    test = np.zeros_like(train)
    test[r:r + layout.half, c:c + layout.half] = True
    if (train & test).any():
        raise CheckFailed("R10", f"{fold}: training squares overlap the held-out quarter")
    return train, test


def origin_ranges(sq: list, crop: int) -> list:
    """Per training square, the first and last row and column of a crop's top-left corner."""
    return [(r0, r1 - crop, c0, c1 - crop) for r0, r1, c0, c1 in sq]


def draw(seed: int, epoch: int, item: int, ranges: list) -> tuple:
    """An item's square, position, flips and rotation, in the real-days post's order."""
    rng = np.random.default_rng((seed, epoch, item))
    rmin, rmax, cmin, cmax = ranges[int(rng.integers(0, 3))]
    r, c = int(rng.integers(rmin, rmax + 1)), int(rng.integers(cmin, cmax + 1))
    return r, c, bool(rng.random() < 0.5), bool(rng.random() < 0.5), int(rng.integers(0, 4))


def order(seed: int, epoch: int, n: int) -> np.ndarray:
    return np.random.default_rng((seed, epoch)).permutation(n)


def batch_items(perm, b: int, batch: int) -> list:
    """Batch b's items, from the epoch's permutation."""
    return [int(v) for v in perm[b * batch:(b + 1) * batch]]


def check_geometry(layout: Layout, fold: str, s: Settings, train: np.ndarray, sq: list) -> None:
    """R10: the training mask and the crops' ranges equal the check module's, built from the
    quarters' geometry."""
    bad = []
    if sq != K.training_squares(fold, layout.half, s.recess):
        bad.append(f"{fold}: training squares {sq}, the check's "
                   f"{K.training_squares(fold, layout.half, s.recess)}")
    if not np.array_equal(train, K.training_mask(fold, layout.half, s.recess)):
        bad.append(f"{fold}: the training mask differs from the check's")
    if origin_ranges(sq, s.crop) != K.crop_ranges(K.training_squares(fold, layout.half,
                                                                     s.recess), s.crop):
        bad.append(f"{fold}: the crops' ranges differ from the check's")
    if bad:
        raise CheckFailed("R10", bad)


# the store's frames

@dataclasses.dataclass
class Frames:
    keys: list              # (cube, map date)
    arrays: list            # per frame, the stored arrays as decoded, read-only
    manifest_sha256: str | None = None
    sha256: dict = dataclasses.field(default_factory=dict)    # frame file, as read


def read_manifest(raw: bytes) -> list:
    out = []
    for line in raw.decode("utf-8").splitlines():
        h, name = line.split("  ")
        out.append((h, name))
    return out


def frame_problems(a: dict, t: int) -> list:
    """A decoded frame against the store's form (pixels_or_colors_build.py)."""
    if set(a) != set(ARRAYS):
        return [f"arrays {sorted(a)}"]
    bad = []
    for k, spec in ARRAYS.items():
        if spec is None:
            continue
        dtype, n = spec
        shape = (n, t, t) if n else (t, t)
        if a[k].dtype != np.dtype(dtype) or a[k].shape != shape:
            bad.append(f"{k}: {a[k].dtype} {a[k].shape}")
    if bad:
        return bad
    if [str(b) for b in a["composite_bands"]] != list(D.BANDS):
        bad.append(f"composite bands {list(a['composite_bands'])}")
    if not np.isin(a["mask"], (0, 1)).all():
        bad.append("a mask other than 0 and 1")
    if not np.isin(a["window"], (0,) + D.WINDOWS).all() or \
            not np.array_equal(a["mask"] == 1, a["window"] > 0):
        bad.append("a window that doesn't match the mask")
    if (a["composite"][:, a["mask"] == 0] != 0).any():
        bad.append("a composite value where the mask is 0")
    if not (np.isfinite(a["composite"]).all() and np.isfinite(a["averaged"]).all()):
        bad.append("a value that isn't finite")
    if not np.isin(a["label"], tuple(range(N_CLASSES)) + (D.IGNORE,)).all():
        bad.append("a label code other than the five classes and the ignore code")
    ignored = a["label"] == D.IGNORE
    if not np.array_equal(a["boundary"] == D.IGNORE, ignored) or \
            not np.isin(a["boundary"][~ignored], (0, 1)).all():
        bad.append("boundary flags that don't match the label")
    return bad


def load_frames(layout: Layout, store: Path, manifest: Path, max_frames=None,
                log=print) -> Frames:
    """Every frame, checked against runs/frames.sha256 before use: the manifest is read once, the
    store's frames/ holds exactly the files it lists, and each frame is decoded from the bytes
    hashed."""
    raw_manifest = Path(manifest).read_bytes()
    listed = read_manifest(raw_manifest)
    want = layout.names()
    names = [n for _, n in listed]
    if sorted(names) != sorted(want) or len(set(names)) != len(names):
        raise CheckFailed("R12", "the manifest doesn't list the plan's frames, each once")
    folder = Path(store) / "frames"
    present = sorted(f"frames/{p.name}" for p in folder.iterdir())
    if present != sorted(want):
        raise CheckFailed("R12", f"the store holds {len(present)} frames, not the manifest's "
                                 f"{len(want)}: {sorted(set(present) ^ set(want))[:5]}")
    sha = dict((n, h) for h, n in listed)
    keys, arrays, seen = [], [], {}
    for name in want[:max_frames] if max_frames else want:
        raw = (Path(store) / name).read_bytes()
        h = S.sha256_bytes(raw)
        if h != sha[name]:
            raise CheckFailed("R12", f"{name}: SHA-256 differs from the manifest")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        bad = frame_problems(a, layout.tile)
        if bad:
            raise CheckFailed("R12", [f"{name}: {x}" for x in bad])
        for v in a.values():
            v.setflags(write=False)
        cube, date = Path(name).stem.rsplit("_", 1)
        keys.append((cube, date))
        arrays.append(a)
        seen[name] = h
    log(f"store: {len(arrays)} frames checked and loaded")
    return Frames(keys, arrays, S.sha256_bytes(raw_manifest), seen)


def synthetic_frames(layout: Layout, n: int, seed: int = 0) -> Frames:
    """Random frames of the layout's size in the store's form, for a smoke run's timing."""
    rng = np.random.default_rng(seed)
    t, keys, arrays = layout.tile, [], []
    for i in range(n):
        mask = (rng.random((t, t)) < 0.95).astype(np.uint8)
        label = rng.integers(0, N_CLASSES, (t, t)).astype(np.uint8)
        label[rng.random((t, t)) < 0.02] = D.IGNORE
        a = {"sr": rng.integers(1, 9000, (4, t, t)).astype(np.int16),
             "averaged": (rng.integers(1, 9000, (4, t, t)) / 10_000).astype(np.float32),
             "composite": (rng.random((10, t, t)) * 0.5 * mask).astype(np.float32),
             "composite_bands": np.array(D.BANDS), "mask": mask,
             "window": (mask * 30).astype(np.uint8), "views": mask.copy(),
             "boundary": K.boundary_flags(label), "label": label}
        for v in a.values():
            v.setflags(write=False)
        keys.append(("synthetic", f"frame-{i}"))
        arrays.append(a)
    return Frames(keys, arrays)


# inputs

def fold_stats(frames: Frames, train: np.ndarray) -> dict:
    """Per pixel size and channel, float64, two passes over the training pixels of every frame:
    Fusion's four bands over all of them, each composite band over those whose mask is 1; the
    mask not normalized. Returns float32 means and standard deviations, with the float64 values
    and the supports."""
    out, shared = {}, {}
    for size in SIZES:
        mean, std = np.zeros(N_CHANNELS), np.ones(N_CHANNELS)
        support = np.zeros(N_CHANNELS, np.int64)
        for c in range(N_CHANNELS):
            if c == MASK:
                continue
            if c >= 4 and c in shared:                    # the composite's, the same for both
                mean[c], std[c], support[c] = shared[c]
                continue
            sel = [_values(a, c, size, train) for a in frames.arrays]
            support[c] = sum(v.size for v in sel)
            if support[c] == 0:
                raise CheckFailed("R10", f"{size} channel {c + 1}: no training pixel")
            mean[c] = sum(float(v.sum()) for v in sel) / support[c]
            std[c] = np.sqrt(sum(float(((v - mean[c]) ** 2).sum()) for v in sel) / support[c])
            if not np.isfinite(std[c]) or std[c] <= 0:
                raise CheckFailed("R10", f"{size} channel {c + 1}: standard deviation {std[c]}")
            if c >= 4:
                shared[c] = (mean[c], std[c], support[c])
        out[size] = {"mean": mean.astype(np.float32), "std": std.astype(np.float32),
                     "mean64": mean, "std64": std, "support": support}
        for v in out[size].values():
            v.setflags(write=False)
    return out


def _values(a: dict, c: int, size: str, train: np.ndarray) -> np.ndarray:
    if c < 4:
        band = D.FUSION_FROM_DISK[c]
        if size == "3 m":
            x = a["sr"][band][train].astype(np.float32) / np.float32(D.SR_SCALE)
        else:
            x = a["averaged"][band][train]
    else:
        x = a["composite"][S2_FROM_STORE[c - 4 - (c > MASK)]][train & (a["mask"] == 1)]
    return x.astype(np.float64)


def float32_problems(stats: dict) -> list:
    """The float32 statistics the inputs use are the cast of the float64 ones checked: per size,
    15 finite values of each, a positive standard deviation, the mask's 0 and 1 with no support,
    each float32 value exactly its float64 value cast, and the composite's channels the same for
    both sizes in both precisions."""
    bad = []
    for size in SIZES:
        st = stats[size]
        for k, dtype in (("mean", np.float32), ("std", np.float32), ("mean64", np.float64),
                         ("std64", np.float64), ("support", np.int64)):
            v = st[k]
            if not isinstance(v, np.ndarray) or v.shape != (N_CHANNELS,) or v.dtype != dtype:
                bad.append(f"{size} {k}: not {N_CHANNELS} values of {np.dtype(dtype)}")
        if bad:
            continue
        if not all(np.isfinite(st[k]).all() for k in ("mean", "std", "mean64", "std64")):
            bad.append(f"{size}: a statistic that isn't finite")
        if not ((st["std"] > 0).all() and (st["std64"] > 0).all()):
            bad.append(f"{size}: a standard deviation that isn't positive")
        if (st["mean64"][MASK], st["std64"][MASK], st["support"][MASK]) != (0.0, 1.0, 0):
            bad.append(f"{size}: the mask's statistics aren't 0, 1 and no support")
        for k in ("mean", "std"):
            if not np.array_equal(st[k], st[f"{k}64"].astype(np.float32)):
                bad.append(f"{size}: the float32 {k} isn't the cast of the float64 {k} checked")
    if not bad:
        for k in ("mean", "std", "mean64", "std64", "support"):
            if not np.array_equal(stats["3 m"][k][4:], stats["averaged"][k][4:]):
                bad.append(f"the composite's {k} differs between the two sizes")
    return bad


def check_stats(stats: dict, frames: Frames, train: np.ndarray) -> dict:
    """R10: the statistics used equal the check module's independent computation from the store's
    arrays, the supports exactly and the float64 means and standard deviations to within 1e-12
    relative, the rounding of two summation orders; and the float32 values the inputs use are
    exactly those float64 values cast."""
    ref = K.statistics(frames.arrays, train)
    bad, worst = float32_problems(stats), 0.0
    if bad:
        raise CheckFailed("R10", bad)
    for size in SIZES:
        if list(stats[size]["support"]) != ref[size]["support"]:
            bad.append(f"{size}: supports {list(stats[size]['support'])}, the check's "
                       f"{ref[size]['support']}")
        for what in ("mean", "std"):
            for c, (a, b) in enumerate(zip(stats[size][f"{what}64"], ref[size][what])):
                rel = abs(a - b) / max(abs(a), abs(b), 1e-300)
                worst = max(worst, rel)
                if not rel <= STATS_REL:
                    bad.append(f"{size} channel {c + 1}: {what} {a!r}, the check's {b!r}")
    if bad:
        raise CheckFailed("R10", bad)
    return {"largest_relative_difference": worst, "tolerance": STATS_REL}


def inputs(a: dict, rows: slice, cols: slice, stats: dict) -> dict:
    """Both 15-channel inputs of a window, normalized: Fusion's red, green, blue and NIR from the
    3 m image or the averaged image, then the composite's B04, B03, B02, B8A, its mask, B05, B06,
    B07, B08, B11 and B12; each (x - mean) / std in float32, the mask as 0 and 1, the composite's
    bands 0 where the mask is 0."""
    m = a["mask"][rows, cols].astype(np.float32)
    comp = a["composite"][:, rows, cols][list(S2_FROM_STORE)]
    mean, std = stats["3 m"]["mean"][4:], stats["3 m"]["std"][4:]   # both sizes' channels 5-15
    s2 = (np.concatenate([comp[:4], m[None], comp[4:]]) - mean[:, None, None]) / \
        std[:, None, None]
    s2 *= m
    s2[MASK - 4] = m
    fusion = {"3 m": a["sr"][:, rows, cols][list(D.FUSION_FROM_DISK)].astype(np.float32)
              / np.float32(D.SR_SCALE),
              "averaged": a["averaged"][:, rows, cols][list(D.FUSION_FROM_DISK)]}
    out = {}
    for size in SIZES:
        x = np.empty((N_CHANNELS,) + m.shape, np.float32)
        x[:4] = (fusion[size] - stats[size]["mean"][:4, None, None]) / \
            stats[size]["std"][:4, None, None]
        x[4:] = s2
        out[size] = x
    return out


def batch_arrays(frames: Frames, items, seed: int, epoch: int, ranges: list, train: np.ndarray,
                 stats: dict, s: Settings) -> tuple:
    """One batch's two 15-channel inputs and labels, and the draws that made it."""
    xs = {size: [] for size in SIZES}
    ys, draws = [], []
    for item in items:
        a = frames.arrays[int(item) // s.crops_per_frame]
        r, c, hf, vf, k = draw(seed, epoch, int(item), ranges)
        rows, cols = slice(r, r + s.crop), slice(c, c + s.crop)
        if not train[rows, cols].all():
            raise CheckFailed("R10", f"item {item}: a crop outside the training squares")
        x = inputs(a, rows, cols, stats)
        y = np.where(train[rows, cols], a["label"][rows, cols], D.IGNORE).astype(np.int64)
        if hf:
            x = {z: v[:, :, ::-1] for z, v in x.items()}
            y = y[:, ::-1]
        if vf:
            x = {z: v[:, ::-1, :] for z, v in x.items()}
            y = y[::-1, :]
        if k:
            x = {z: np.rot90(v, k, (1, 2)) for z, v in x.items()}
            y = np.rot90(y, k, (0, 1))
        for z in SIZES:
            xs[z].append(np.ascontiguousarray(x[z]))
        ys.append(np.ascontiguousarray(y))
        draws.append((int(item), r, c, hf, vf, k))
    return {z: np.stack(xs[z]) for z in SIZES}, np.stack(ys), draws


def stats32(stats: dict) -> dict:
    return {z: (stats[z]["mean"], stats[z]["std"]) for z in SIZES}


def check_batch(x: dict, y: torch.Tensor, draws: list, ref: dict) -> None:
    """R11: the batch's inputs and targets, as the arms receive them, equal the check module's
    second construction from the store's arrays, and its draws the declared generators'."""
    bad = []
    if draws != ref["draws"]:
        bad.append("the draws differ from the declared generators'")
    if ref["outside"]:
        bad.append(f"items {ref['outside']}: a crop outside the training squares")
    for z in SIZES:
        if not torch.equal(x[z], torch.from_numpy(ref[z]).to(x[z].device)):
            bad.append(f"the {z} input differs from the check's construction")
    if not torch.equal(y, torch.from_numpy(ref["y"]).to(y.device)):
        bad.append("the targets differ from the check's construction")
    if bad:
        raise CheckFailed("R11", bad)


# the arms

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def build_four(seed: int, n_classes: int, weights="imagenet") -> nn.Module:
    """The near-infrared post's network: built with four input channels after seeding."""
    import segmentation_models_pytorch as smp
    seed_all(seed)
    return smp.Unet("resnet34", encoder_weights=weights, in_channels=4, classes=n_classes)


def widen(model: nn.Module) -> nn.Module:
    """The first convolution with 15 input channels, the 11 new filters 0."""
    m = copy.deepcopy(model)
    old = m.encoder.conv1
    new = nn.Conv2d(N_CHANNELS, old.out_channels, old.kernel_size, old.stride, old.padding,
                    bias=old.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :4] = old.weight
    m.encoder.conv1 = new
    return m


def tensors(model, opt=None) -> list:
    out = list(model.parameters()) + list(model.buffers())
    if opt is not None:
        out += [v for st in opt.state.values() for v in st.values() if torch.is_tensor(v)]
    return out


def check_start(arms: dict, reference: nn.Module, s: Settings | None = None) -> None:
    """R11 at the start: every arm the widened reference, its 11 other filters 0, in separate
    storage."""
    ref = dict(reference.named_parameters()) | dict(reference.named_buffers())
    bad = []
    for name, (model, _) in arms.items():
        for k, v in list(model.named_parameters()) + list(model.named_buffers()):
            if k == "encoder.conv1.weight":
                if v.shape[1] != N_CHANNELS or not torch.equal(v[:, :4], ref[k]) or \
                        torch.count_nonzero(v[:, 4:]):
                    bad.append(f"{name}: the first convolution isn't the start")
            elif not torch.equal(v, ref[k]):
                bad.append(f"{name}: {k} differs from the start")
    if bad:
        raise CheckFailed("R11", bad)
    check_state(arms, steps=0, s=s)


def check_state(arms: dict, steps: int, s: Settings | None = None) -> None:
    """R11: each optimizer is an AdamW with one group, which owns exactly its arm's parameters and
    holds a state for each, every state has taken `steps` steps, the settings are the run's, no
    tensor is shared between arms, and inactive filters are 0."""
    bad, seen = [], {}
    for name, (model, opt) in arms.items():
        params = list(model.parameters())
        owned = [p for g in opt.param_groups for p in g["params"]]
        if type(opt) is not torch.optim.AdamW or len(opt.param_groups) != 1:
            bad.append(f"{name}: not one AdamW group ({type(opt).__name__}, "
                       f"{len(opt.param_groups)} groups)")
        if len(owned) != len({id(p) for p in owned}) or \
                {id(p) for p in owned} != {id(p) for p in params}:
            bad.append(f"{name}: its optimizer doesn't own exactly its parameters")
        groups = [(g["lr"], g["weight_decay"]) for g in opt.param_groups]
        if s is not None and any(x != (s.lr, s.weight_decay) for x in groups):
            bad.append(f"{name}: optimizer settings {groups}")
        for t in tensors(model, opt):
            if t.numel() == 0:
                continue
            ptr = t.untyped_storage().data_ptr()
            if seen.setdefault(ptr, name) != name:
                bad.append(f"{name}: a tensor shared with {seen[ptr]}")
        if steps:
            got = [float(opt.state[p]["step"]) if "step" in opt.state.get(p, {}) else None
                   for p in params]
            if any(v != steps for v in got) or len(opt.state) != len(params):
                bad.append(f"{name}: optimizer steps {sorted(set(map(str, got)))} over "
                           f"{len(opt.state)} states, not {steps} for each of {len(params)}")
        elif opt.state:
            bad.append(f"{name}: an optimizer state before any step")
        k = D.ARMS[name][1]
        if torch.count_nonzero(model.encoder.conv1.weight[:, k:]):
            bad.append(f"{name}: an inactive channel's filter isn't 0")
    if bad:
        raise CheckFailed("R11", bad)


def arm_input(x: torch.Tensor, k: int) -> torch.Tensor:
    a = x.clone()
    a[:, k:] = 0
    return a


def arm_inputs(x: dict) -> dict:
    return {name: arm_input(x[size], k) for name, (size, k) in D.ARMS.items()}


def check_inputs(x: dict, arms_x: dict) -> None:
    """R11 on one input: the two pixel sizes equal in channels 5 to 15, masks 0 and 1, uncovered
    pixels' composite bands 0, each arm's input its pixel size's with the channels after its
    active ones 0."""
    bad = []
    if not torch.equal(x["3 m"][:, 4:], x["averaged"][:, 4:]):
        bad.append("the two pixel sizes' inputs differ in channels 5 to 15")
    for size in SIZES:
        mk = x[size][:, MASK]
        if torch.count_nonzero((mk != 0) & (mk != 1)):
            bad.append(f"{size}: a mask other than 0 and 1")
        s2 = torch.cat([x[size][:, 4:MASK], x[size][:, MASK + 1:]], 1)
        if torch.count_nonzero(s2.permute(1, 0, 2, 3)[:, mk == 0]):
            bad.append(f"{size}: an uncovered pixel's composite band isn't 0")
    for name, a in arms_x.items():
        size, k = D.ARMS[name]
        if not torch.equal(a[:, :k], x[size][:, :k]) or torch.count_nonzero(a[:, k:]):
            bad.append(f"{name}: its input isn't the {size} input with the channels after {k} "
                       f"at 0")
    if bad:
        raise CheckFailed("R11", bad)


# scores

def confusion(pred: torch.Tensor, true: torch.Tensor, k: int = N_CLASSES) -> np.ndarray:
    keep = true != D.IGNORE
    t, p = true[keep], pred[keep]
    return torch.bincount(t * k + p, minlength=k * k).reshape(k, k).cpu().numpy().astype(np.int64)


def scores(cm: np.ndarray, classes) -> dict:
    tp = np.diag(cm).astype(float)
    sup, prd = cm.sum(1).astype(float), cm.sum(0).astype(float)
    union = sup + prd - tp
    iou = np.divide(tp, union, out=np.full(len(classes), np.nan), where=(sup > 0) & (union > 0))
    return {"confusion": cm.tolist(),
            "iou": {c: (float(v) if np.isfinite(v) else None) for c, v in zip(classes, iou)},
            "miou": float(iou.mean()) if (sup > 0).all() and np.isfinite(iou).all() else None}


def share(cm: np.ndarray) -> float | None:
    """The share of pixels predicted as their labelled class, undefined for an empty matrix."""
    total = int(cm.sum())
    return float(np.trace(cm) / total) if total else None


def check_confusions(got: dict, ref: dict, labelled: np.ndarray, regions: tuple | None,
                     key: tuple) -> None:
    """R13 for one quarter and arm: the three matrices equal the check module's recount; each has
    the five classes and whole, non-negative counts; the quarter's row sums are its labelled pixels
    by class; the boundary and interior matrices' row sums are the build's counts (boundary.csv)
    where given; and the two sum to the quarter's exactly."""
    bad = []
    for r in ("quarter", "boundary", "interior"):
        g = got[r]
        if g.shape != (N_CLASSES, N_CLASSES) or g.dtype != np.int64 or (g < 0).any():
            bad.append(f"{r}: a matrix of {g.shape} {g.dtype}, or a negative count")
        elif not np.array_equal(g, ref[r]):
            bad.append(f"{r}: the matrix differs from the check's recount")
    if not bad:
        if not np.array_equal(got["quarter"].sum(1), labelled):
            bad.append("the quarter's row sums aren't its labelled pixels")
        if not np.array_equal(got["boundary"] + got["interior"], got["quarter"]):
            bad.append("boundary and interior don't sum to the quarter")
        if regions is not None and (list(got["boundary"].sum(1)) != list(regions[0]) or
                                    list(got["interior"].sum(1)) != list(regions[1])):
            bad.append("row sums differ from the build's boundary and interior pixels")
    if bad:
        raise CheckFailed("R13", [f"{' '.join(map(str, key))}: {x}" for x in bad])


def fingerprint(model, opt) -> list:
    """The SHA-256 of every parameter and buffer by name, and of the optimizer's state by
    parameter and its settings, one entry at a time."""
    def digest(t):
        a = t.detach().cpu().contiguous()
        raw = a.reshape(-1).view(torch.uint8).numpy().tobytes() if a.numel() else b""
        return (str(a.dtype), tuple(a.shape), hashlib.sha256(raw).hexdigest())
    out = [(k, digest(v)) for k, v in model.named_parameters()]
    out += [(k, digest(v)) for k, v in model.named_buffers()]
    if opt is not None:
        index = {id(p): i for i, p in enumerate(model.parameters())}
        for g in opt.param_groups:
            out.append(("group", json.dumps({k: v for k, v in g.items() if k != "params"},
                                            sort_keys=True, default=str),
                        [index.get(id(p)) for p in g["params"]]))
        for p, st in opt.state.items():
            out.append(("state", index.get(id(p)),
                        sorted((k, digest(v) if torch.is_tensor(v) else repr(v))
                               for k, v in st.items())))
    return out


def start_sha256(model) -> str:
    """One SHA-256 over every parameter and buffer of the start, by name."""
    return hashlib.sha256(json.dumps(fingerprint(model, None)).encode()).hexdigest()


def score_all(arms: dict, frames: Frames, layout: Layout, fold: str, stats: dict,
              regions: dict | None, device) -> dict:
    """Each arm in evaluation mode, gradients off, on every frame's held-out quarter, the whole
    frame as input: R10's mode and state checks, R11's on the whole-frame inputs and their second
    construction, and R13's recount of every confusion matrix before the predictions go."""
    classes = list(D.CLASSES)
    r0, c0 = layout.quarters()[fold]
    rows, cols = slice(r0, r0 + layout.half), slice(c0, c0 + layout.half)
    out = {name: [] for name in arms}
    before = {name: fingerprint(m, o) for name, (m, o) in arms.items()}
    for model, _ in arms.values():
        model.eval()
        if any(m.training for m in model.modules()):
            raise CheckFailed("R10", "a module in training mode during scoring")
    with torch.no_grad():
        if torch.is_grad_enabled():
            raise CheckFailed("R10", "gradients on during scoring")
        s32 = stats32(stats)
        for key, a in zip(frames.keys, frames.arrays):
            full = inputs(a, slice(None), slice(None), stats)
            ref = K.rebuild_frame(a, s32)
            if any(not np.array_equal(full[z], ref[z]) for z in SIZES):
                raise CheckFailed("R11", f"{key}: the whole-frame input differs from the check's "
                                         f"construction")
            x = {z: torch.from_numpy(full[z])[None].to(device) for z in SIZES}
            if any(not torch.equal(x[z], torch.from_numpy(ref[z])[None].to(device))
                   for z in SIZES):
                raise CheckFailed("R11", f"{key}: the whole-frame input on the device differs "
                                         f"from the check's construction")
            ax = arm_inputs(x)
            check_inputs(x, ax)
            lab_np, flags_np = a["label"][rows, cols], a["boundary"][rows, cols]
            lab = torch.from_numpy(lab_np.astype(np.int64)).to(device)
            flags = torch.from_numpy(flags_np.astype(np.int64)).to(device)
            ignore = torch.full_like(lab, D.IGNORE)
            truth = {"quarter": lab, "boundary": torch.where(flags == 1, lab, ignore),
                     "interior": torch.where(flags == 0, lab, ignore)}
            labelled = np.bincount(lab_np[lab_np != D.IGNORE].astype(np.int64),
                                   minlength=N_CLASSES)
            qkey = (key[0], key[1], fold)
            reg = regions.get(qkey) if regions is not None else None
            if regions is not None and reg is None:
                raise CheckFailed("R13", f"{' '.join(qkey)}: not in boundary.csv")
            for name, (model, _) in arms.items():
                whole = model(ax[name]).argmax(1)[0]
                if tuple(whole.shape) != a["label"].shape or int(whole.min()) < 0 or \
                        int(whole.max()) >= N_CLASSES:
                    raise CheckFailed("R13", f"{' '.join(qkey)} {name}: predictions of shape "
                                             f"{tuple(whole.shape)} or outside the classes")
                pred = whole[rows, cols]
                got = {r: confusion(pred, t) for r, t in truth.items()}
                again = K.recount(whole.cpu().numpy().astype(np.uint8), a["label"],
                                  a["boundary"], fold)
                check_confusions(got, again, labelled, reg, qkey + (name,))
                out[name].append({"cube": key[0], "date": key[1], "quarter": fold,
                                  "labelled": labelled.tolist(),
                                  **scores(got["quarter"], classes),
                                  "confusion_boundary": got["boundary"].tolist(),
                                  "confusion_interior": got["interior"].tolist(),
                                  "share_boundary": share(got["boundary"]),
                                  "share_interior": share(got["interior"])})
                del pred, whole
    for name, (model, opt) in arms.items():
        model.train()
        if not all(m.training for m in model.modules()):
            raise CheckFailed("R10", f"{name}: training mode not restored after scoring")
        if fingerprint(model, opt) != before[name]:
            raise CheckFailed("R10", f"{name}: scoring changed its state")
    return out


# the build and the plan (R12, R14)

def read_regions(raw: bytes) -> dict:
    """boundary.csv's boundary and interior pixels by class, per (place, map date, quarter)."""
    out = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        key = (r["cube"], r["map_date"], r["quarter"])
        if key in out:
            raise CheckFailed("R13", f"{' '.join(key)}: repeated in boundary.csv")
        out[key] = (tuple(int(r[f"boundary_{c}"]) for c in D.CLASSES),
                    tuple(int(r[f"interior_{c}"]) for c in D.CLASSES))
    return out


def preflight(runs: Path, plan: dict, state: dict | None, layout: Layout = LAYOUT) -> dict:
    """Before a run loads anything: the build's audit, read once, naming this plan, every build
    check passed, each build record with the SHA-256 the audit gives it (runs/inputs.sha256 and
    runs/frames.sha256 among them), the frames' manifest complete and each key once, and the
    records committed when git is used. Returns the build's identity, which the run's record
    carries."""
    runs = Path(runs)
    audit_path = runs / "build_audit.json"
    files = [runs / n for n in BUILD_RECORDS]
    missing = [p.name for p in [audit_path] + files if not p.exists()]
    if missing:
        raise CheckFailed("R14", f"the build's records are absent: {missing}")
    if state is not None:
        untracked = untracked_files([audit_path] + files)
        if untracked:
            raise CheckFailed("commit", f"the build's records aren't committed: {untracked}")
    raw = audit_path.read_bytes()
    audit = json.loads(raw)
    bad = []
    if audit.get("plan_sha256") != plan:
        bad.append("the build's audit names another plan or amendment")
    if audit.get("checks") != {f"R{i}": "pass" for i in range(1, 10)} | {"R14": "build part"}:
        bad.append(f"the build's checks {audit.get('checks')}")
    got = {p.name: S.sha256(p) for p in files}
    want = audit.get("records_sha256") or {}
    bad += [f"{n}: SHA-256 differs from the build's audit" for n in BUILD_RECORDS
            if want.get(n) != got[n]]
    names = [n for _, n in read_manifest((runs / "frames.sha256").read_bytes())]
    if sorted(names) != sorted(layout.names()) or len(set(names)) != len(names):
        bad.append("frames.sha256 doesn't list the plan's frames, each once")
    if bad:
        raise CheckFailed("R14", bad)
    return {"build_audit_sha256": S.sha256_bytes(raw),
            "inputs_sha256": got["inputs.sha256"], "frames_sha256": got["frames.sha256"],
            "boundary_sha256": got["boundary.csv"], "commit": (audit.get("git") or {}).get(
                "commit"), "code_sha256": audit.get("code_sha256")}


def untracked_files(paths, root: Path = D.REPO) -> list:
    """The paths git doesn't track; with clean status, tracked files equal their commit."""
    return [Path(p).name for p in paths if not B.tracked(p, root)]


def bound_to_build(rec: dict, build: dict, runs: Path) -> list:
    """After the run: it read the manifest and the list of inputs the build's audit names, and
    that audit and its boundary counts are unchanged."""
    runs = Path(runs)
    bad = []
    if rec.get("store_manifest_sha256") != build["frames_sha256"]:
        bad.append("the store's manifest isn't the build's")
    if rec.get("inputs_sha256") != build["inputs_sha256"]:
        bad.append("the list of dataset files isn't the build's")
    if rec.get("boundary_sha256") != build["boundary_sha256"]:
        bad.append("the boundary counts aren't the build's")
    if S.sha256(runs / "build_audit.json") != build["build_audit_sha256"]:
        bad.append("the build's audit changed during the run")
    return bad


def launcher_code() -> dict:
    """The launcher's SHA-256 where it is present; the public copy has none."""
    return {S.relative(LAUNCHER, D.REPO): S.sha256(LAUNCHER)} if LAUNCHER.exists() else {}


def settings_problems(layout: Layout, s: Settings) -> list:
    """R12: the run that counts uses the plan's settings, uncapped, on the plan's frames."""
    bad = []
    if s.smoke:
        return bad
    if dataclasses.replace(s, smoke=False) != SETTINGS:
        bad.append(f"settings {dataclasses.asdict(s)} aren't the plan's")
    if layout != LAYOUT:
        bad.append("the frames aren't the plan's")
    return bad


# the run

def run(layout: Layout, s: Settings, fold: str, seed: int, store: Path, manifest: Path,
        inputs_list: Path, regions_file: Path | None = None, device=None, weights="imagenet",
        out_models: Path | None = None, keep_scores: bool = True, frames: Frames | None = None,
        expect_gpu: str | None = None, log=print) -> dict:
    bad = settings_problems(layout, s)
    if bad:
        raise CheckFailed("R12", bad)
    if fold not in D.FOLDS or seed not in D.SEEDS:
        raise CheckFailed("R12", f"fold {fold} or seed {seed} isn't the plan's")
    if frames is not None and not s.smoke:
        raise CheckFailed("R12", "frames other than the store's outside a smoke run")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    if not s.smoke:
        if device.type != "cuda" or weights != "imagenet" or out_models is None:
            raise CheckFailed("R12", f"a run that counts needs a GPU, ImageNet weights and a "
                                     f"folder for the weights (device {device}, weights "
                                     f"{weights}, folder {out_models})")
        if regions_file is None or not Path(inputs_list).exists():
            raise CheckFailed("R12", "a run that counts needs the build's records")
    if expect_gpu is not None and gpu != expect_gpu:
        raise CheckFailed("R12", f"this run has {gpu}, and the runs use {expect_gpu}")
    inputs_sha = S.sha256(inputs_list) if Path(inputs_list).exists() else None
    regions, regions_sha = None, None
    if regions_file is not None:
        raw = Path(regions_file).read_bytes()
        regions, regions_sha = read_regions(raw), S.sha256_bytes(raw)
    t0 = time.time()
    if frames is None:
        frames = load_frames(layout, store, manifest, s.max_frames, log)
    n_frames = len(frames.arrays)
    if not s.smoke and n_frames != len(layout.keys()):
        raise CheckFailed("R12", f"{n_frames} frames")
    train, _ = masks(layout, fold, s.recess)
    sq = squares(layout, fold, s.recess)
    check_geometry(layout, fold, s, train, sq)
    ranges = origin_ranges(sq, s.crop)
    stats = fold_stats(frames, train)
    stats_check = check_stats(stats, frames, train)
    s32 = stats32(stats)
    n_items = n_frames * s.crops_per_frame
    per_epoch = n_items // s.batch
    if not s.smoke and per_epoch != s.batches_per_epoch:
        raise CheckFailed("R12", f"{per_epoch} batches an epoch")
    if s.max_batches:
        per_epoch = min(per_epoch, s.max_batches)

    reference = build_four(seed, N_CLASSES, weights)
    start = widen(reference)
    start_hash = start_sha256(start)
    arms = {}
    for name in D.ARMS:
        m = copy.deepcopy(start).to(device)
        arms[name] = (m, torch.optim.AdamW(m.parameters(), lr=s.lr, weight_decay=s.weight_decay))
    check_start(arms, reference.to(device), s)
    del reference, start
    crit = nn.CrossEntropyLoss(ignore_index=D.IGNORE)
    history, evaluations, steps, recounted = [], {}, 0, 0
    for ep in range(1, s.epochs + 1):
        perm = order(seed, ep, n_items)
        if [int(v) for v in perm] != K.epoch_order(seed, ep, n_items) or \
                sorted(int(v) for v in perm) != list(range(n_items)):
            raise CheckFailed("R11", f"epoch {ep}: the items aren't the declared permutation")
        own = K.epoch_order(seed, ep, n_items)
        fed = []
        loss_sum = {name: torch.zeros((), device=device) for name in arms}
        t_ep = time.time()
        for b in range(per_epoch):
            items = batch_items(perm, b, s.batch)
            xb, yb, drawn = batch_arrays(frames, items, seed, ep, ranges, train, stats, s)
            x = {z: torch.from_numpy(xb[z]).to(device) for z in SIZES}
            y = torch.from_numpy(yb).to(device)
            check_batch(x, y, drawn, K.rebuild_batch(frames.arrays, own[b * s.batch:(b + 1) *
                                                                        s.batch], seed, ep, sq,
                                                     s.crop, s.crops_per_frame, s32, train))
            fed += [d[0] for d in drawn]
            ax = arm_inputs(x)
            check_inputs(x, ax)
            for name, (model, opt) in arms.items():
                model.train()
                if not all(m.training for m in model.modules()):
                    raise CheckFailed("R10", f"{name}: a training step outside training mode")
                opt.zero_grad(set_to_none=True)
                loss = crit(model(ax[name]), y)
                loss.backward()
                opt.step()
                loss_sum[name] += loss.detach()
            steps += 1
            check_state(arms, steps, s)
            bad = [name for name, v in loss_sum.items() if not torch.isfinite(v)]
            if bad:
                raise CheckFailed("loss", f"{bad}: a loss that isn't finite at epoch {ep}, "
                                          f"batch {b}")
        if fed != own[:per_epoch * s.batch]:
            raise CheckFailed("R11", f"epoch {ep}: the items fed aren't the declared "
                                     f"permutation's, each once")
        if device.type == "cuda":
            torch.cuda.synchronize()
        entry = {"epoch": ep, "batches": per_epoch, "seconds": round(time.time() - t_ep, 2),
                 **{name: float(loss_sum[name]) / per_epoch for name in arms}}
        line = f"epoch {ep}/{s.epochs}  {entry['seconds']:.1f} s"
        if ep in s.eval_epochs:
            t_sc = time.time()
            sc = score_all(arms, frames, layout, fold, stats, regions, device)
            recounted += 3 * sum(len(v) for v in sc.values())
            entry["scoring_seconds"] = round(time.time() - t_sc, 2)
            check_state(arms, steps, s)
            evaluations[str(ep)] = sc if keep_scores else None
            line += f"  scored in {entry['scoring_seconds']:.1f} s"
        history.append(entry)
        log(line)

    saved = {}
    if out_models is not None and not s.smoke:
        out_models.mkdir(parents=True, exist_ok=False)
        for name, (model, _) in arms.items():
            path = out_models / f"{fold}_s{seed}_{name}_ep{s.epochs}.pt"
            torch.save({"state_dict": model.state_dict(), "arm": name, "fold": fold,
                        "seed": seed, "epoch": s.epochs}, path)
            saved[name] = {"file": path.name, "sha256": S.sha256(path)}
    if frames.manifest_sha256 is not None and S.sha256(manifest) != frames.manifest_sha256:
        raise CheckFailed("R12", "the store's manifest changed during the run")
    if inputs_sha is not None and S.sha256(inputs_list) != inputs_sha:
        raise CheckFailed("R12", f"{Path(inputs_list).name} changed during the run")
    if regions_sha is not None and S.sha256(regions_file) != regions_sha:
        raise CheckFailed("R13", f"{Path(regions_file).name} changed during the run")
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None
    import segmentation_models_pytorch as smp
    return {
        "fold": fold, "seed": seed, "smoke": s.smoke, "settings": dataclasses.asdict(s),
        "frames": [list(k) for k in frames.keys], "n_frames": n_frames,
        "frames_sha256": frames.sha256, "classes": list(D.CLASSES),
        "arms": {name: list(v) for name, v in D.ARMS.items()}, "channels": list(D.CHANNELS),
        "gpu": gpu, "device": device.type, "peak_gib": peak,
        "software": {**S.versions(), "torch": torch.__version__, "smp": smp.__version__,
                     "cuda": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version()
                     if torch.backends.cudnn.is_available() else None},
        "store_manifest_sha256": frames.manifest_sha256, "inputs_sha256": inputs_sha,
        "boundary_sha256": regions_sha, "start_sha256": start_hash,
        "normalization": {z: {"mean": stats[z]["mean64"].tolist(),
                              "std": stats[z]["std64"].tolist(),
                              "support": stats[z]["support"].tolist()} for z in SIZES}
        | {"check": stats_check},
        "checks": {"R10": "passed", "R11": "passed", "R12": "run part", "R13": "run part",
                   "R14": "run part"},
        "recounted_matrices": recounted, "steps": steps, "history": history,
        "evaluations": evaluations, "weights": saved, "seconds": round(time.time() - t0, 1),
    }


def claim(path: Path, owner: dict) -> None:
    """An exclusive claim on a fold and seed, held from before the run until its record is
    published; another run of the pair stops. A claim left by a run that died is removed by hand,
    and the removal recorded."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise CheckFailed("outputs", f"{path} exists: another run holds this fold and seed, or "
                                     f"one died holding it ({path.read_text()[:300]})")
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(owner))


def publish(src: Path, dst: Path) -> None:
    """A file put in place without replacing one: a second run's file never overwrites the
    first's."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except FileExistsError:
        raise CheckFailed("outputs", f"{dst} exists")
    src.unlink()


def publish_models(staging: Path, saved: dict, models: Path) -> None:
    """The six checkpoints, each with the SHA-256 its record gives, moved from the run's staging
    folder without replacing any."""
    for name, w in saved.items():
        if S.sha256(staging / w["file"]) != w["sha256"]:
            raise CheckFailed("R14", f"{name}: the staged weights differ from the record")
    for w in saved.values():
        publish(staging / w["file"], models / w["file"])
    staging.rmdir()


def publish_record(out: Path, data: bytes) -> None:
    """The run's record, written beside its place (the folder made first, as a reproduction's
    is new) and put there without replacing one."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.writing-{os.getpid()}")
    tmp.write_bytes(data)
    try:
        publish(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fold", choices=list(D.FOLDS), required=True)
    ap.add_argument("--seed", type=int, choices=list(D.SEEDS), required=True)
    ap.add_argument("--store", type=Path, default=D.STORE)
    ap.add_argument("--smoke", action="store_true",
                    help="2 epochs of 4 batches on 8 frames, written to runs/smoke/, no scores")
    ap.add_argument("--synthetic", action="store_true",
                    help="a smoke run on random frames of the real size, for time and memory")
    ap.add_argument("--without-git", action="store_true")
    ap.add_argument("--without-plan", action="store_true",
                    help="a reproduction from a copy without the plan, written to "
                         "runs/reproduction/ and recorded as such")
    ap.add_argument("--expect-gpu", help="the GPU model the runs use; another stops the run")
    a = ap.parse_args(argv)
    a.smoke = a.smoke or a.synthetic
    s = Settings(epochs=2, eval_epochs=(2,), max_frames=8, max_batches=4, smoke=True) \
        if a.smoke else SETTINGS
    space = "reproduction" if a.without_plan else ""
    out_dir = D.RUNS / "smoke" if a.smoke else D.RUNS / space
    models = MODELS / space
    pair = f"{a.fold}_s{a.seed}"
    out = out_dir / f"{pair}{'_synthetic' if a.synthetic else ''}.json"
    counted = not a.smoke and not a.without_plan
    lock = LOCKS / f"{space or 'counted'}_{pair}.lock"
    held = False
    try:
        if out.exists() and not a.smoke:
            raise CheckFailed("outputs", f"{out.name} exists")
        state = None if a.without_git else S.git_state()
        if state is not None and not a.smoke:
            S.check_commit(state, "before the run")
        S.check_imported()
        plan = B.plan_state()
        if plan == B.ABSENT and not a.without_plan:
            raise CheckFailed("R14", "the plan is absent; a reproduction runs with --without-plan")
        if plan != B.ABSENT and a.without_plan:
            raise CheckFailed("R14", "a reproduction runs from a copy without the plan, and this "
                                     "copy has it")
        if counted and a.without_git:
            raise CheckFailed("R14", "a run that counts needs git")
        if counted and not LAUNCHER.exists():
            raise CheckFailed("R14", f"a run that counts runs from {LAUNCHER.name}")
        code = {S.relative(f, D.REPO): S.sha256(f) for f in CODE_FILES}
        launcher = launcher_code()
        build = None if a.synthetic else preflight(D.RUNS, plan, None if a.smoke else state)
        staging = None
        if not a.smoke:
            claim(lock, {"fold": a.fold, "seed": a.seed, "host": os.uname().nodename,
                         "pid": os.getpid(), "job": os.environ.get("SLURM_JOB_ID"),
                         "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            held = True
            if out.exists():
                raise CheckFailed("outputs", f"{out.name} exists: published while this run "
                                             f"waited for its claim")
            staging = models / ".staging" / f"{pair}_{os.getpid()}"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rec = run(LAYOUT, s, a.fold, a.seed, a.store, D.RUNS / "frames.sha256",
                      D.RUNS / "inputs.sha256",
                      regions_file=None if a.synthetic else D.RUNS / "boundary.csv",
                      out_models=staging, keep_scores=not a.smoke, expect_gpu=a.expect_gpu,
                      frames=synthetic_frames(LAYOUT, 8) if a.synthetic else None)
        rec["nondeterministic_ops"] = sorted({str(w.message) for w in caught
                                              if "deterministic" in str(w.message)})
        if state is not None and not a.smoke:
            after = S.git_state()
            S.check_commit(after, "before writing")
            if after["commit"] != state["commit"]:
                raise CheckFailed("R14", "the code changed during the run")
        if {S.relative(f, D.REPO): S.sha256(f) for f in CODE_FILES} != code or \
                launcher_code() != launcher:
            raise CheckFailed("R14", "the code files or the launcher changed during the run")
        if build is not None:
            bad = bound_to_build(rec, build, D.RUNS)
            if bad:
                raise CheckFailed("R14", bad)
        rec["plan_sha256"] = plan
        rec["reproduction"] = a.without_plan
        rec["build"] = build
        rec["code"] = {**(state or {"git": "not used"}), "files": code,
                       "launcher": next(iter(launcher.values()), None)}
        if staging is not None:
            publish_models(staging, rec["weights"], models)
        if a.smoke:
            S.write_atomic(out, S.json_bytes(rec))
        else:
            publish_record(out, S.json_bytes(rec))
    except CheckFailed as e:
        print(f"stopped: {e}")
        return 2
    finally:
        if held:
            lock.unlink(missing_ok=True)
    shown = out.relative_to(D.REPO) if out.is_relative_to(D.REPO) else out
    print(f"wrote {shown}; {rec['steps']} steps on {rec['gpu']}, "
          f"{rec['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
