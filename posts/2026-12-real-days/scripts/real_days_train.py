"""Train one fold and seed of the four arms: the label-date image alone, and with the composites
of one, two or three 30-day blocks before it.

    python posts/2026-12-real-days/scripts/real_days_train.py --fold NW --seed 0
    python posts/2026-12-real-days/scripts/real_days_train.py --fold NW --seed 0 --smoke

The arms are four models from one start, each with its own optimizer, trained on the same
batches: each batch is built once with all 19 channels, and each arm's input is that batch with
the channels after its active ones set to 0. Checks R8 to R10 run as the run goes. The held-out
quarter is scored at each evaluation epoch, in evaluation mode, with the whole frame as input.
A smoke run is capped, written to runs/smoke/, and records no held-out score.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import io
import json
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_days_build as B  # noqa: E402
import real_days_design as D  # noqa: E402

CheckFailed = B.CheckFailed
CODE_FILES = (Path(__file__), Path(B.__file__), Path(D.__file__)) + B.SHARED
CONFUSION_PAIRS = (("agriculture", "forest_veg"), ("forest_veg", "agriculture"))


@dataclasses.dataclass(frozen=True)
class Settings:
    recess: int = D.RECESS
    crop: int = D.CROP
    crops_per_frame: int = D.CROPS_PER_FRAME
    batch: int = D.BATCH
    batches_per_epoch: int = D.BATCHES_PER_EPOCH
    epochs: int = D.EPOCHS
    eval_epochs: tuple = D.EVAL_EPOCHS
    lr: float = D.LR
    weight_decay: float = D.WEIGHT_DECAY
    max_frames: int | None = None
    max_batches: int | None = None
    smoke: bool = False


SETTINGS = Settings()


# geometry

def squares(design, fold: str, recess: int) -> list:
    """The fold's three training squares, (row0, row1, col0, col1), ends exclusive."""
    h, out = design.quarter, []
    for q, r0, c0 in design.quarters:
        if q == fold:
            continue
        rows = (r0, h - recess) if r0 == 0 else (h + recess, r0 + h)
        cols = (c0, h - recess) if c0 == 0 else (h + recess, c0 + h)
        out.append((*rows, *cols))
    return out


def masks(design, fold: str, recess: int) -> tuple:
    train = np.zeros((design.tile, design.tile), bool)
    for r0, r1, c0, c1 in squares(design, fold, recess):
        train[r0:r1, c0:c1] = True
    test = np.zeros_like(train)
    test[design.slices()[fold]] = True
    if (train & test).any():
        raise CheckFailed("R8", f"{fold}: training squares overlap the held-out quarter")
    return train, test


def draw(seed: int, epoch: int, item: int, sq: list, crop: int) -> tuple:
    """An item's square, position, flips and rotation, in the near-infrared post's order."""
    rng = np.random.default_rng((seed, epoch, item))
    r0, r1, c0, c1 = sq[int(rng.integers(0, 3))]
    r, c = int(rng.integers(r0, r1 - crop + 1)), int(rng.integers(c0, c1 - crop + 1))
    return r, c, bool(rng.random() < 0.5), bool(rng.random() < 0.5), int(rng.integers(0, 4))


def order(seed: int, epoch: int, n: int) -> np.ndarray:
    return np.random.default_rng((seed, epoch)).permutation(n)


# inputs

@dataclasses.dataclass
class Frames:
    keys: list           # (cube, date)
    x: list              # (19, H, W) float32, unnormalized; masks as 0 and 1
    label: list          # (H, W) int64, retained classes and the ignore code
    manifest_sha256: str | None = None   # of the manifest bytes the frames were checked against


def read_manifest(raw: bytes) -> list:
    out = []
    for line in raw.decode("utf-8").splitlines():
        h, name = line.split("  ")
        out.append((h, name))
    return out


def load_frames(design, store: Path, manifest: Path, max_frames=None, log=print) -> Frames:
    """Every frame's file, checked against runs/composites.sha256 before use: the manifest is read
    once, the store holds exactly the files it lists, and each frame is decoded from the bytes
    hashed."""
    raw_manifest, manifest_sha = B.read_once(manifest)
    listed = read_manifest(raw_manifest)
    want = [f"{p.cube}_{d.isoformat()}.npz" for p in design.places for d in design.label_dates]
    if sorted(n for _, n in listed) != sorted(want):
        raise CheckFailed("store", "the manifest doesn't list the design's frames")
    present = sorted(p.name for p in Path(store).iterdir())
    if present != sorted(want):
        raise CheckFailed("store", f"the store holds {len(present)} files, not the manifest's "
                                   f"{len(want)}: {sorted(set(present) ^ set(want))[:5]}")
    sha = dict((n, h) for h, n in listed)
    keys, xs, labels = [], [], []
    names = want[:max_frames] if max_frames else want
    for name in names:
        raw, h = B.read_once(Path(store) / name)
        if h != sha[name]:
            raise CheckFailed("store", f"{name}: SHA-256 differs from the manifest")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        t = design.tile
        shapes = {"label_sr": (4, t, t), "composites": (12, t, t), "masks": (3, t, t),
                  "label": (t, t)}
        if {k: v.shape for k, v in a.items()} != shapes:
            raise CheckFailed("store", f"{name}: arrays of shapes {[v.shape for v in a.values()]}")
        if a["masks"].dtype != np.uint8 or not np.isin(a["masks"], (0, 1)).all():
            raise CheckFailed("store", f"{name}: a mask other than 0 and 1, or not uint8")
        m = a["masks"].astype(bool)
        comp = a["composites"].reshape(3, 4, t, t)
        if (comp[~np.broadcast_to(m[:, None], comp.shape)] != 0).any():
            raise CheckFailed("store", f"{name}: a composite value where its mask is 0")
        x = np.zeros((D.N_CHANNELS, t, t), np.float32)
        x[:4] = a["label_sr"][list(D.SR_TO_RGBN)].astype(np.float32) / np.float32(D.SR_SCALE)
        for b in range(3):
            x[4 + 5 * b: 8 + 5 * b] = comp[b] / np.float32(D.SR_SCALE)
            x[8 + 5 * b] = a["masks"][b]
        x.setflags(write=False)
        cube, date = name[:-4].rsplit("_", 1)
        keys.append((cube, date))
        xs.append(x)
        labels.append(a["label"].astype(np.int64))
    log(f"store: {len(xs)} frames checked and loaded")
    return Frames(keys, xs, labels, manifest_sha)


def synthetic_frames(design, n: int, seed: int = 0) -> Frames:
    """Random frames of the design's size, for a smoke run's timing and checks on a GPU."""
    rng = np.random.default_rng(seed)
    keys, xs, labels = [], [], []
    t = design.tile
    for i in range(n):
        x = np.zeros((D.N_CHANNELS, t, t), np.float32)
        x[:4] = rng.integers(1, 9000, (4, t, t)).astype(np.float32) / np.float32(D.SR_SCALE)
        for b in range(3):
            m = (rng.random((t, t)) < 0.9).astype(np.float32)
            x[4 + 5 * b: 8 + 5 * b] = rng.integers(1, 9000, (4, t, t)) * m / np.float32(D.SR_SCALE)
            x[8 + 5 * b] = m
        x.setflags(write=False)
        keys.append(("synthetic", f"frame-{i}"))
        xs.append(x)
        labels.append(rng.integers(0, len(design.classes), (t, t)).astype(np.int64))
    return Frames(keys, xs, labels)


def mask_channel(c: int) -> int | None:
    """The mask channel whose block a composite channel belongs to, or None."""
    if c < 4 or (c - 4) % 5 == 4:
        return None
    return 4 + 5 * ((c - 4) // 5) + 4


def is_mask(c: int) -> bool:
    return c >= 4 and (c - 4) % 5 == 4


def fold_stats(frames: Frames, train: np.ndarray) -> tuple:
    """Per channel, float64, two passes over the training pixels: the label date's bands over
    all of them, each composite band over those covered in its block; masks 0 and 1."""
    n = D.N_CHANNELS
    mean, std = np.zeros(n), np.ones(n)
    support = np.zeros(n, np.int64)
    for c in range(n):
        if is_mask(c):
            continue
        m = mask_channel(c)
        sel = [(x[c][train & (x[m] == 1)] if m is not None else x[c][train]).astype(np.float64)
               for x in frames.x]
        support[c] = sum(v.size for v in sel)
        if support[c] == 0:
            raise CheckFailed("R8", f"channel {c}: no training pixel")
        mean[c] = sum(v.sum() for v in sel) / support[c]
        std[c] = np.sqrt(sum(((v - mean[c]) ** 2).sum() for v in sel) / support[c])
        if not np.isfinite(std[c]) or std[c] <= 0:
            raise CheckFailed("R8", f"channel {c}: standard deviation {std[c]}")
    return mean.astype(np.float32), std.astype(np.float32), support


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Normalized channels; masks as they are; uncovered composite bands 0 by the mask."""
    out = (x - mean[:, None, None]) / std[:, None, None]
    for c in range(D.N_CHANNELS):
        if is_mask(c):
            out[c] = x[c]
        elif mask_channel(c) is not None:
            out[c] *= x[mask_channel(c)]
    return out.astype(np.float32)


def batch_arrays(frames, items, seed, epoch, sq, region_y, mean, std, s: Settings) -> tuple:
    """H90's 19 channels and the labels of one batch, and the draws that made it."""
    xs, ys, draws = [], [], []
    for item in items:
        i = item // s.crops_per_frame
        r, c, hf, vf, k = draw(seed, epoch, int(item), sq, s.crop)
        win = (slice(r, r + s.crop), slice(c, c + s.crop))
        if not region_y[1][win].all():
            raise CheckFailed("R8", f"item {item}: a crop outside the training squares")
        x = normalize(frames.x[i][:, win[0], win[1]], mean, std)
        y = region_y[0][i][win].copy()
        if hf:
            x, y = x[:, :, ::-1], y[:, ::-1]
        if vf:
            x, y = x[:, ::-1, :], y[::-1, :]
        if k:
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (0, 1))
        xs.append(np.ascontiguousarray(x))
        ys.append(np.ascontiguousarray(y))
        draws.append((int(item), r, c, hf, vf, k))
    return np.stack(xs), np.stack(ys), draws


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
    """The first convolution with 19 input channels, the 15 new filters 0."""
    m = copy.deepcopy(model)
    old = m.encoder.conv1
    new = nn.Conv2d(D.N_CHANNELS, old.out_channels, old.kernel_size, old.stride, old.padding,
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
    """R9 at the start: every arm the widened reference, history filters 0, separate storage."""
    ref = dict(reference.named_parameters()) | dict(reference.named_buffers())
    bad = []
    for name, (model, _) in arms.items():
        for k, v in list(model.named_parameters()) + list(model.named_buffers()):
            if k == "encoder.conv1.weight":
                if not torch.equal(v[:, :4], ref[k]) or torch.count_nonzero(v[:, 4:]):
                    bad.append(f"{name}: the first convolution isn't the start")
            elif not torch.equal(v, ref[k]):
                bad.append(f"{name}: {k} differs from the start")
    if bad:
        raise CheckFailed("R9", bad)
    check_state(arms, steps=0, s=s)


def check_state(arms: dict, steps: int, s: Settings | None = None) -> None:
    """R9: each optimizer owns its arm's parameters and holds a state for each, every state has
    taken `steps` steps, the optimizer's settings are the run's, no tensor is shared between arms,
    and inactive filters are 0."""
    bad, seen = [], {}
    for name, (model, opt) in arms.items():
        params = list(model.parameters())
        owned = [p for g in opt.param_groups for p in g["params"]]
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
        k = dict(D.ARMS)[name]
        if torch.count_nonzero(model.encoder.conv1.weight[:, k:]):
            bad.append(f"{name}: an inactive channel's filter isn't 0")
    if bad:
        raise CheckFailed("R9", bad)


def arm_input(x: torch.Tensor, k: int) -> torch.Tensor:
    a = x.clone()
    a[:, k:] = 0
    return a


def check_inputs(x: torch.Tensor, arms_x: dict) -> None:
    """R9 on one input: nesting, inactive channels 0, uncovered bands and masks 0."""
    bad = []
    for b in range(3):
        mk = x[:, 8 + 5 * b]
        if torch.count_nonzero((mk != 0) & (mk != 1)):
            bad.append(f"block {b + 1}: a mask other than 0 and 1")
        m = mk == 0
        if torch.count_nonzero(x[:, 4 + 5 * b: 8 + 5 * b].permute(1, 0, 2, 3)[:, m]):
            bad.append(f"block {b + 1}: an uncovered pixel's band isn't 0")
    for name, a in arms_x.items():
        k = dict(D.ARMS)[name]
        if not torch.equal(a[:, :k], x[:, :k]) or torch.count_nonzero(a[:, k:]):
            bad.append(f"{name}: its input isn't H90's with the channels after {k} at 0")
    if bad:
        raise CheckFailed("R9", bad)


# scores

def confusion(pred: torch.Tensor, true: torch.Tensor, k: int) -> np.ndarray:
    keep = true != D.IGNORE
    t, p = true[keep], pred[keep]
    return torch.bincount(t * k + p, minlength=k * k).reshape(k, k).cpu().numpy().astype(np.int64)


def scores(cm: np.ndarray, classes) -> dict:
    tp = np.diag(cm).astype(float)
    sup, prd = cm.sum(1).astype(float), cm.sum(0).astype(float)
    union = sup + prd - tp
    iou = np.divide(tp, union, out=np.full(len(classes), np.nan), where=(sup > 0) & (union > 0))
    rates = {}
    for a, b in CONFUSION_PAIRS:
        i, j = classes.index(a), classes.index(b)
        rates[f"{a}_to_{b}"] = float(cm[i, j] / sup[i]) if sup[i] > 0 else None
    return {"confusion": cm.tolist(),
            "iou": {c: (float(v) if np.isfinite(v) else None) for c, v in zip(classes, iou)},
            "miou": float(iou.mean()) if (sup > 0).all() and np.isfinite(iou).all() else None,
            "confusion_rate": rates}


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


def score_all(arms, frames, fold, mean, std, test, design, device) -> dict:
    """Each arm in evaluation mode, gradients off, on every frame's held-out quarter; R8's state
    check and R9's input checks on the whole-frame inputs."""
    k = len(design.classes)
    sl = design.slices()[fold]
    out = {name: [] for name in arms}
    before = {name: fingerprint(m, o) for name, (m, o) in arms.items()}
    for model, _ in arms.values():
        model.eval()
        if any(m.training for m in model.modules()):
            raise CheckFailed("R8", "a module in training mode during scoring")
    with torch.no_grad():
        if torch.is_grad_enabled():
            raise CheckFailed("R8", "gradients on during scoring")
        for key, x, lab in zip(frames.keys, frames.x, frames.label):
            xt = torch.from_numpy(normalize(x, mean, std))[None].to(device)
            y = torch.from_numpy(np.where(test, lab, D.IGNORE))[None].to(device)
            ax = {name: arm_input(xt, dict(D.ARMS)[name]) for name in arms}
            check_inputs(xt, ax)
            for name, (model, _) in arms.items():
                pred = model(ax[name]).argmax(1)
                cm = confusion(pred, y, k)
                out[name].append({"cube": key[0], "date": key[1], "quarter": fold,
                                  "labelled": int((lab[sl] != D.IGNORE).sum()),
                                  **scores(cm, list(design.classes))})
    for name, (model, opt) in arms.items():
        model.train()
        if not all(m.training for m in model.modules()):
            raise CheckFailed("R8", f"{name}: training mode not restored after scoring")
        if fingerprint(model, opt) != before[name]:
            raise CheckFailed("R8", f"{name}: scoring changed its state")
    return out


# the run

LAUNCHER = D.POST / "slurm" / "real_days_runs.sbatch"
BUILD_FILES = ("composites.sha256", "inputs.sha256", "composite_audit.json")


def preflight(runs: Path, plan: dict, state: dict | None, without_plan: bool) -> dict:
    """Before a run that counts loads anything: the frozen plan, unless a reproduction says it is
    absent; the build's three records committed, when git is used; and the build's audit, read
    once, naming this plan, all of R1 to R7 passed and the manifests as they are now, with a
    complete code record, its commit and a clean tree when this run counts, and the same SHA-256
    as this run's code for every file both hash. Returns the build's identity, which the run's
    record carries and the analysis compares."""
    if plan.get("plan") == "absent" and not without_plan:
        raise CheckFailed("plan", "the plan is absent; a reproduction runs with --without-plan")
    files = [Path(runs) / n for n in BUILD_FILES]
    missing = [p.name for p in files if not p.exists()]
    if missing:
        raise CheckFailed("R12", f"the build's records are absent: {missing}")
    if state is not None:
        untracked = B.untracked(files)
        if untracked:
            raise CheckFailed("commit", f"the build's records aren't committed: {untracked}")
    raw, audit_sha = B.read_once(files[2])
    audit = json.loads(raw)
    want = {"composites_sha256": B.sha256(files[0]), "inputs_sha256": B.sha256(files[1])}
    if {k: audit.get(k) for k in want} != want or \
            audit.get("checks") != {f"R{i}": "passed" for i in range(1, 8)} or \
            audit.get("plan") != plan:
        raise CheckFailed("R12", "the build's audit doesn't match its manifests, its checks or "
                                 "this plan")
    code = audit.get("code") or {}
    bad = B.code_record_problems(code, B.CODE_FILES, state is not None and not without_plan)
    bad += [f"{f}: the build's and this run's differ"
            for f in B.differing(code.get("files") or {}, B.code_hashes(CODE_FILES))]
    if bad:
        raise CheckFailed("R12", [f"the build's code: {x}" for x in bad])
    return {"composite_audit_sha256": audit_sha, "commit": code.get("commit"),
            "files": code.get("files"), **want}


def bound_to_build(rec: dict, build: dict, runs: Path) -> list:
    """After the run: it used the manifests the build's audit names, and that audit is
    unchanged."""
    bad = []
    if rec.get("store_manifest_sha256") != build["composites_sha256"]:
        bad.append("the store's manifest isn't the build's")
    if rec.get("inputs_sha256") != build["inputs_sha256"]:
        bad.append("the list of dataset files isn't the build's")
    if B.sha256(Path(runs) / "composite_audit.json") != build["composite_audit_sha256"]:
        bad.append("the build's audit changed during the run")
    return bad


def settings_problems(design, s: Settings) -> list:
    """R10: the run that counts uses the plan's settings, uncapped, on the design's frames."""
    bad = []
    if s.smoke:
        return bad
    if dataclasses.replace(s, smoke=False) != SETTINGS:
        bad.append(f"settings {dataclasses.asdict(s)} aren't the plan's")
    if design != D.DESIGN:
        bad.append("the design isn't the plan's")
    return bad


def run(design, s: Settings, fold: str, seed: int, store: Path, manifest: Path,
        inputs_list: Path, device=None, weights="imagenet", out_models: Path | None = None,
        keep_scores: bool = True, frames: Frames | None = None, expect_gpu: str | None = None,
        log=print) -> dict:
    bad = settings_problems(design, s)
    if bad:
        raise CheckFailed("R10", bad)
    if fold not in [q for q, _, _ in design.quarters] or seed not in D.SEEDS:
        raise CheckFailed("R10", f"fold {fold} or seed {seed} isn't the plan's")
    if frames is not None and not s.smoke:
        raise CheckFailed("R10", "frames other than the store's outside a smoke run")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    if not s.smoke:
        if device.type != "cuda" or weights != "imagenet" or out_models is None:
            raise CheckFailed("R10", f"a run that counts needs a GPU, ImageNet weights and a "
                                     f"folder for the weights (device {device}, weights "
                                     f"{weights}, folder {out_models})")
        if not Path(inputs_list).exists():
            raise CheckFailed("R12", f"{Path(inputs_list).name} is absent")
    if expect_gpu is not None and gpu != expect_gpu:
        raise CheckFailed("R10", f"this run has {gpu}, and the runs use {expect_gpu}")
    inputs_sha = B.sha256(inputs_list) if Path(inputs_list).exists() else None
    t0 = time.time()
    if frames is None:
        frames = load_frames(design, store, manifest, s.max_frames, log)
    n_frames = len(frames.x)
    if not s.smoke and n_frames != design.n_frames:
        raise CheckFailed("R10", f"{n_frames} frames")
    train, test = masks(design, fold, s.recess)
    sq = squares(design, fold, s.recess)
    mean, std, support = fold_stats(frames, train)
    region_y = ([np.where(train, lab, D.IGNORE) for lab in frames.label], train)
    n_items = n_frames * s.crops_per_frame
    per_epoch = n_items // s.batch
    if not s.smoke and per_epoch != s.batches_per_epoch:
        raise CheckFailed("R10", f"{per_epoch} batches an epoch")
    if s.max_batches:
        per_epoch = min(per_epoch, s.max_batches)

    reference = build_four(seed, len(design.classes), weights)
    start = widen(reference)
    start_hash = start_sha256(start)
    arms = {}
    for name, _ in D.ARMS:
        m = copy.deepcopy(start).to(device)
        arms[name] = (m, torch.optim.AdamW(m.parameters(), lr=s.lr, weight_decay=s.weight_decay))
    check_start(arms, reference.to(device), s)
    del reference, start
    crit = nn.CrossEntropyLoss(ignore_index=D.IGNORE)
    history, evaluations, steps = [], {}, 0
    for ep in range(1, s.epochs + 1):
        perm = order(seed, ep, n_items)
        loss_sum = {name: 0.0 for name in arms}
        t_ep = time.time()
        for b in range(per_epoch):
            items = perm[b * s.batch:(b + 1) * s.batch]
            xb, yb, _ = batch_arrays(frames, items, seed, ep, sq, region_y, mean, std, s)
            x = torch.from_numpy(xb).to(device)
            y = torch.from_numpy(yb).to(device)
            ax = {name: arm_input(x, dict(D.ARMS)[name]) for name in arms}
            check_inputs(x, ax)
            for name, (model, opt) in arms.items():
                model.train()
                opt.zero_grad(set_to_none=True)
                loss = crit(model(ax[name]), y)
                if not torch.isfinite(loss):
                    raise CheckFailed("loss", f"{name}: a loss of {float(loss)} at epoch {ep}, "
                                              f"batch {b}")
                loss.backward()
                opt.step()
                loss_sum[name] += float(loss.detach())
            steps += 1
            check_state(arms, steps, s)
        if device.type == "cuda":
            torch.cuda.synchronize()
        entry = {"epoch": ep, "batches": per_epoch, "seconds": round(time.time() - t_ep, 2),
                 **{name: loss_sum[name] / per_epoch for name in arms}}
        line = f"epoch {ep}/{s.epochs}  {entry['seconds']:.1f} s"
        if ep in s.eval_epochs:
            t_sc = time.time()
            sc = score_all(arms, frames, fold, mean, std, test, design, device)
            entry["scoring_seconds"] = round(time.time() - t_sc, 2)
            check_state(arms, steps, s)
            evaluations[str(ep)] = sc if keep_scores else None
            line += f"  scored in {entry['scoring_seconds']:.1f} s"
        history.append(entry)
        log(line)

    saved = {}
    if out_models is not None and not s.smoke:
        out_models.mkdir(parents=True, exist_ok=True)
        for name, (model, _) in arms.items():
            path = out_models / f"{fold}_s{seed}_{name}_ep{s.epochs}.pt"
            torch.save({"state_dict": model.state_dict(), "arm": name, "fold": fold,
                        "seed": seed, "epoch": s.epochs}, path)
            saved[name] = {"file": path.name, "sha256": B.sha256(path)}
    if frames.manifest_sha256 is not None and B.sha256(manifest) != frames.manifest_sha256:
        raise CheckFailed("store", "the store's manifest changed during the run")
    if inputs_sha is not None and B.sha256(inputs_list) != inputs_sha:
        raise CheckFailed("R12", f"{Path(inputs_list).name} changed during the run")
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None
    import segmentation_models_pytorch as smp
    return {
        "fold": fold, "seed": seed, "smoke": s.smoke, "settings": dataclasses.asdict(s),
        "frames": [list(k) for k in frames.keys], "n_frames": n_frames,
        "classes": list(design.classes), "arms": dict(D.ARMS),
        "gpu": gpu, "device": device.type, "peak_gib": peak,
        "software": {**B.versions(), "torch": torch.__version__, "smp": smp.__version__,
                     "cuda": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version()
                     if torch.backends.cudnn.is_available() else None},
        "store_manifest_sha256": frames.manifest_sha256, "inputs_sha256": inputs_sha,
        "start_sha256": start_hash,
        "normalization": {"mean": mean.tolist(), "std": std.tolist(),
                          "support": support.tolist()},
        "checks": {"R8": "passed", "R9": "passed", "R10": "passed"},
        "steps": steps, "history": history, "evaluations": evaluations, "weights": saved,
        "seconds": round(time.time() - t0, 1),
    }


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
                    help="a reproduction from a copy without the plan, recorded as such")
    ap.add_argument("--expect-gpu", help="the GPU model the runs use; another stops the run")
    a = ap.parse_args(argv)
    a.smoke = a.smoke or a.synthetic
    s = Settings(epochs=2, eval_epochs=(2,), max_frames=8, max_batches=4, smoke=True) \
        if a.smoke else SETTINGS
    out_dir = D.RUNS / "smoke" if a.smoke else D.RUNS
    out = out_dir / f"{a.fold}_s{a.seed}{'_synthetic' if a.synthetic else ''}.json"
    try:
        if out.exists() and not a.smoke:
            raise CheckFailed("outputs", f"{out.name} exists")
        state = None if a.without_git else B.git_state()
        if state is not None and not a.smoke:
            B.check_commit(state, "before the run")
        plan = B.plan_state()
        code = B.code_hashes(CODE_FILES)
        launcher = B.sha256(LAUNCHER) if LAUNCHER.exists() else None
        build = None if a.smoke else preflight(D.RUNS, plan, state, a.without_plan)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rec = run(D.DESIGN, s, a.fold, a.seed, a.store, D.RUNS / "composites.sha256",
                      D.RUNS / "inputs.sha256", out_models=D.RUNS / "models",
                      keep_scores=not a.smoke, expect_gpu=a.expect_gpu,
                      frames=synthetic_frames(D.DESIGN, 8) if a.synthetic else None)
        rec["nondeterministic_ops"] = sorted({str(w.message) for w in caught
                                              if "deterministic" in str(w.message)})
        if state is not None and not a.smoke:
            after = B.git_state()
            B.check_commit(after, "before writing")
            if after["commit"] != state["commit"]:
                raise CheckFailed("commit", "the code changed during the run")
        if B.code_hashes(CODE_FILES) != code or \
                (B.sha256(LAUNCHER) if LAUNCHER.exists() else None) != launcher:
            raise CheckFailed("commit", "the code files or the launcher changed during the run")
        if build is not None:
            bad = bound_to_build(rec, build, D.RUNS)
            if bad:
                raise CheckFailed("R12", bad)
        rec["plan"] = plan
        rec["build"] = build
        rec["code"] = {**(state or {"git": "not used"}), "files": code, "launcher": launcher}
    except CheckFailed as e:
        print(f"stopped: {e}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"wrote {B.relative(out, D.REPO)}; {rec['steps']} steps on {rec['gpu']}, "
          f"{rec['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
