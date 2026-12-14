"""Post 4's training run: the geometry and draws against the near-infrared post's and the check
module's, normalization from training pixels only, every batch against its second construction,
and R10 to R14 failing on the broken arms, inputs, scores and records the plan names. Models are
built without ImageNet weights, on small frames in the store's form, on the CPU."""
from __future__ import annotations

import csv
import dataclasses
import importlib
import io
import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
pytest.importorskip("rasterio")

import pixels_or_colors_fixtures as W  # noqa: E402

M = W.modules()
D, K, S = M.design, M.check, M.S
T = importlib.import_module("pixels_or_colors_train")
CheckFailed = S.CheckFailed

TILE, HALF = 128, 64
SMALL = T.Settings(recess=8, crop=32, crops_per_frame=2, batch=2, batches_per_epoch=2, epochs=2,
                   eval_epochs=(1, 2), max_batches=2, smoke=True)
PLAN = {"plan.json": D.PLAN_SHA256, "plan.md": D.PLAN_MD_SHA256,
        "amendments.json": D.AMENDMENTS_SHA256}


def tiny():
    return T.Layout(("6466_3380_13",), ("2018-04-01", "2018-05-01"), TILE, HALF)


def frame_arrays(rng, empty=False):
    mask = (rng.random((TILE, TILE)) < 0.8).astype(np.uint8)
    if empty:
        mask[:] = 0
    label = rng.integers(0, 5, (TILE, TILE)).astype(np.uint8)
    label[:3, :5] = D.IGNORE
    label[70:74, 70:80] = D.IGNORE
    label[80:110, 10:40] = D.IGNORE                       # inside NW's training squares
    label[10:40, 80:110] = D.IGNORE
    label[96:, 96:] = 1                                   # a region without boundary pixels
    return {"sr": rng.integers(1, 9000, (4, TILE, TILE)).astype(np.int16),
            "averaged": (rng.integers(1, 9000, (4, TILE, TILE)) / 10_000).astype(np.float32),
            "composite": (rng.random((10, TILE, TILE)) * 0.4 - 0.02).astype(np.float32) * mask,
            "composite_bands": np.array(D.BANDS), "mask": mask,
            "window": np.where(mask == 1, rng.choice([30, 60, 90], (TILE, TILE)), 0
                               ).astype(np.uint8),
            "views": (mask * rng.integers(1, 5, (TILE, TILE))).astype(np.uint8),
            "boundary": K.boundary_flags(label), "label": label}


def records(store):
    """The build's records, beside the store, as runs/ is beside data/pixels-or-colors/."""
    return store.parent / f"{store.name}_runs"


def manifest(store):
    return records(store) / "frames.sha256"


def inputs_list(store):
    return records(store) / "inputs.sha256"


def regions(store):
    return records(store) / "boundary.csv"


def boundary_rows(layout, frames):
    rows = []
    for (cube, day), a in zip(layout.keys(), frames):
        for q, (r, c) in layout.quarters().items():
            lab = a["label"][r:r + layout.half, c:c + layout.half]
            fl = a["boundary"][r:r + layout.half, c:c + layout.half]
            rows.append({"cube": cube, "map_date": day, "quarter": q,
                         **{f"boundary_{n}": int(((lab == k) & (fl == 1)).sum())
                            for k, n in enumerate(D.CLASSES)},
                         **{f"interior_{n}": int(((lab == k) & (fl == 0)).sum())
                            for k, n in enumerate(D.CLASSES)}})
    return rows


def write_store(folder, layout, seed=0, change=None, empty=False):
    rng = np.random.default_rng(seed)
    lines, frames = [], []
    for name in layout.names():
        a = frame_arrays(rng, empty)
        if change is not None:
            change(a)
        raw = S.save_counts(folder / name, a)
        lines.append(f"{S.sha256_bytes(raw)}  {name}")
        frames.append(a)
    runs = records(folder)
    runs.mkdir(parents=True, exist_ok=True)
    manifest(folder).write_text("\n".join(lines) + "\n")
    inputs_list(folder).write_text("0" * 64 + "  planet/x.tif\n")
    fields = ["cube", "map_date", "quarter"] + [f"boundary_{c}" for c in D.CLASSES] + \
        [f"interior_{c}" for c in D.CLASSES]
    regions(folder).write_bytes(S.csv_bytes(fields, boundary_rows(layout, frames)))
    return folder


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return write_store(tmp_path_factory.mktemp("w") / "store", tiny())


@pytest.fixture
def store(base):
    return base


def run(store, s=SMALL, layout=None, **kw):
    kw.setdefault("regions_file", regions(store))
    return T.run(layout or tiny(), s, "NW", 0, store, manifest(store), inputs_list(store),
                 weights=None, device="cpu", log=lambda *a: None, **kw)


def frames_of(store):
    return T.load_frames(tiny(), store, manifest(store), log=lambda *a: None)


# geometry and draws

@pytest.mark.parametrize("fold", D.FOLDS)
def test_squares_masks_and_ranges_are_the_near_infrared_posts_and_the_checks(fold):
    from geoaiwatch import folds
    sq = T.squares(T.LAYOUT, fold, D.RECESS)
    assert sq == folds.train_blocks(fold) == K.training_squares(fold, 512, D.RECESS)
    train, test = T.masks(T.LAYOUT, fold, D.RECESS)
    assert np.array_equal(train, folds.TRAIN_MASKS[fold])
    assert np.array_equal(test, folds.TEST_MASKS[fold])
    T.check_geometry(T.LAYOUT, fold, T.SETTINGS, train, sq)
    ranges = T.origin_ranges(sq, D.CROP)
    assert ranges == K.crop_ranges(sq, D.CROP)
    for item in (0, 5, 767):
        r, c, *rest = T.draw(1, 7, item, ranges)
        assert (r, c) == folds.train_crop_origin(fold, np.random.default_rng((1, 7, item)),
                                                 D.CROP)
        assert (r, c, *rest) == K.item_draws(1, 7, item, sq, D.CROP)


def test_draws_change_each_epoch_and_repeat_with_the_seed():
    ranges = T.origin_ranges(T.squares(T.LAYOUT, "NW", D.RECESS), D.CROP)
    a = [T.draw(0, 1, i, ranges) for i in range(50)]
    assert a == [T.draw(0, 1, i, ranges) for i in range(50)]
    assert a != [T.draw(0, 2, i, ranges) for i in range(50)]
    assert a != [T.draw(1, 1, i, ranges) for i in range(50)]
    assert list(T.order(0, 1, 768)) == K.epoch_order(0, 1, 768)
    assert sorted(T.order(0, 1, 768)) == list(range(768))
    assert not np.array_equal(T.order(0, 1, 768), T.order(0, 2, 768))


def test_the_plans_frames_and_the_turns_of_the_check_module():
    assert len(T.LAYOUT.keys()) == 96
    assert T.LAYOUT.names()[0] == "frames/6466_3380_13_2018-01-01.npz"
    assert T.LAYOUT.keys()[24] == ("6730_3430_13", "2018-01-01")
    assert K.CHANNELS == D.CHANNELS and K.FUSION_ON_DISK == D.FUSION_DISK
    a = np.arange(3 * 4 * 6).reshape(3, 4, 6)
    for hf in (False, True):
        for vf in (False, True):
            for k in range(4):
                b = a[..., ::-1] if hf else a
                b = b[..., ::-1, :] if vf else b
                assert np.array_equal(K.turned(a, hf, vf, k), np.rot90(b, k, (1, 2)))


# the store and the inputs

def test_the_inputs_are_the_stored_arrays_in_the_plans_channel_order(store):
    f = frames_of(store)
    a = f.arrays[0]
    unit = {z: {"mean": np.zeros(15, np.float32), "std": np.ones(15, np.float32)}
            for z in T.SIZES}
    x = T.inputs(a, slice(None), slice(None), unit)
    rgbn = [D.FUSION_DISK.index(b) for b in ("red", "green", "blue", "nir")]
    assert np.array_equal(x["3 m"][:4], a["sr"][rgbn].astype(np.float32) / np.float32(10_000))
    assert np.array_equal(x["averaged"][:4], a["averaged"][rgbn])
    for c, name in enumerate(D.CHANNELS[4:], start=4):
        want = a["mask"] if name == "mask" else a["composite"][D.BANDS.index(name)]
        assert np.array_equal(x["3 m"][c], want) and np.array_equal(x["averaged"][c], want)
    assert f.sha256 == {n: h for h, n in T.read_manifest(manifest(store).read_bytes())}


def corrupt(a):
    raw = bytearray(a)
    raw[len(raw) // 2] ^= 0xFF
    return bytes(raw)


@pytest.mark.parametrize("broken", ["a changed byte", "an extra file", "composite where mask 0",
                                    "bands reordered", "boundary flags", "window and mask",
                                    "a label code"])
def test_the_store_is_refused_when_a_frame_isnt_the_builds(tmp_path, broken):
    changes = {
        "composite where mask 0": lambda a: a["composite"].__setitem__(
            (slice(None),) + tuple(np.argwhere(a["mask"] == 0)[0]), 0.1),
        "bands reordered": lambda a: a.__setitem__("composite_bands",
                                                   np.array(D.BANDS[::-1])),
        "boundary flags": lambda a: a["boundary"].__setitem__((0, 0), 1),
        "window and mask": lambda a: a["window"].__setitem__(
            tuple(np.argwhere(a["mask"] == 1)[0]), 0),
        "a label code": lambda a: a["label"].__setitem__((5, 5), 7),
    }
    s = write_store(tmp_path / "s", tiny(), change=changes.get(broken))
    if broken == "a changed byte":
        p = s / tiny().names()[0]
        p.write_bytes(corrupt(p.read_bytes()))
    elif broken == "an extra file":
        (s / "frames" / "extra.npz").write_bytes(b"x")
    with pytest.raises(CheckFailed, match="R12"):
        frames_of(s)


def test_normalization_reads_training_pixels_only_and_agrees_with_the_check(store):
    f = frames_of(store)
    train, _ = T.masks(tiny(), "NW", 8)
    m0 = T.fold_stats(f, train)
    got = T.check_stats(m0, f, train)
    assert got["largest_relative_difference"] <= 1e-12
    ref = K.statistics(f.arrays, train)
    for z in T.SIZES:
        assert list(m0[z]["support"]) == ref[z]["support"]
        assert m0[z]["support"][T.MASK] == 0 and m0[z]["support"][0] == 2 * train.sum()
    assert np.array_equal(m0["3 m"]["mean"][4:], m0["averaged"]["mean"][4:])
    assert not np.array_equal(m0["3 m"]["mean"][:4], m0["averaged"]["mean"][:4])

    def stats_after(change):
        arrays = [dict(a) for a in f.arrays]
        a = {k: v.copy() for k, v in arrays[0].items()}
        change(a)
        arrays[0] = a
        return T.fold_stats(T.Frames(f.keys, arrays), train)

    out = stats_after(lambda a: a["sr"].__setitem__((slice(None), ~train), 1))
    assert all(np.array_equal(out[z]["mean"], m0[z]["mean"]) for z in T.SIZES)
    r, c = np.argwhere(train & (f.arrays[0]["mask"] == 0))[0]
    out = stats_after(lambda a: a["composite"].__setitem__((2, r, c), 0.9))
    assert np.array_equal(out["3 m"]["mean64"], m0["3 m"]["mean64"])
    r, c = np.argwhere(train & (f.arrays[0]["mask"] == 1))[0]
    out = stats_after(lambda a: a["composite"].__setitem__((D.BANDS.index("B04"), r, c), 0.9))
    assert out["3 m"]["mean64"][4] != m0["3 m"]["mean64"][4]


def test_r10_normalization_that_differs_from_the_check_or_has_no_support(store, tmp_path):
    f = frames_of(store)
    train, _ = T.masks(tiny(), "NW", 8)
    st = T.fold_stats(f, train)
    st["averaged"]["mean64"] = st["averaged"]["mean64"].copy()
    st["averaged"]["mean64"][2] *= 1 + 1e-9
    with pytest.raises(CheckFailed, match="R10"):
        T.check_stats(st, f, train)
    st = T.fold_stats(f, train)
    st["3 m"]["support"] = st["3 m"]["support"].copy()
    st["3 m"]["support"][5] -= 1
    with pytest.raises(CheckFailed, match="R10"):
        T.check_stats(st, f, train)
    s = write_store(tmp_path / "s", tiny(), empty=True)
    with pytest.raises(CheckFailed, match="R10"):
        T.fold_stats(frames_of(s), train)


def test_uncovered_bands_are_0_after_normalization_and_the_sizes_share_channels_5_to_15(store):
    f = frames_of(store)
    st = T.fold_stats(f, T.masks(tiny(), "NW", 8)[0])
    x = T.inputs(f.arrays[0], slice(None), slice(None), st)
    off = f.arrays[0]["mask"] == 0
    for z in T.SIZES:
        s2 = np.delete(x[z][4:], T.MASK - 4, axis=0)
        assert not s2[:, off].any() and s2[:, ~off].any()
        assert np.array_equal(x[z][T.MASK], f.arrays[0]["mask"])
    assert np.array_equal(x["3 m"][4:], x["averaged"][4:])
    ref = K.rebuild_frame(f.arrays[0], T.stats32(st))
    assert all(np.array_equal(x[z], ref[z]) for z in T.SIZES)


# R10 and R11 in batches

def test_every_batch_equals_its_second_construction(store):
    f = frames_of(store)
    train, _ = T.masks(tiny(), "NW", 8)
    sq = T.squares(tiny(), "NW", 8)
    st = T.fold_stats(f, train)
    ignored = []
    for epoch in (1, 2, 3):
        items = [int(v) for v in T.order(0, epoch, 4)]
        xb, yb, drawn = T.batch_arrays(f, items, 0, epoch, T.origin_ranges(sq, 32), train, st,
                                       SMALL)
        ref = K.rebuild_batch(f.arrays, items, 0, epoch, sq, 32, 2, T.stats32(st), train)
        T.check_batch({z: torch.from_numpy(xb[z]) for z in T.SIZES}, torch.from_numpy(yb),
                      drawn, ref)
        ignored.append((yb == D.IGNORE).mean())
    assert 0 < max(ignored) < 1


def test_r10_a_crop_outside_the_training_squares(store):
    f = frames_of(store)
    train, _ = T.masks(tiny(), "NW", 8)
    st = T.fold_stats(f, train)
    with pytest.raises(CheckFailed, match="R10"):
        T.batch_arrays(f, [0, 1], 0, 1, [(0, 8, 0, 8)] * 3, train, st, SMALL)


def test_r10_a_training_mask_of_another_fold(store, monkeypatch):
    masks = T.masks
    monkeypatch.setattr(T, "masks", lambda layout, fold, recess: masks(layout, "NE", recess))
    with pytest.raises(CheckFailed, match="R10.*training mask differs"):
        run(store)


def test_r10_training_squares_of_another_fold_or_crop_ranges_one_too_far(monkeypatch):
    train = T.masks(T.LAYOUT, "NW", D.RECESS)[0]
    nw, ne = T.squares(T.LAYOUT, "NW", D.RECESS), T.squares(T.LAYOUT, "NE", D.RECESS)
    with pytest.raises(CheckFailed, match="R10.*training squares"):
        T.check_geometry(T.LAYOUT, "NW", T.SETTINGS, train, ne)
    ranges = T.origin_ranges
    monkeypatch.setattr(T, "origin_ranges", lambda sq, crop: [
        (a, b + 1, c, d) for a, b, c, d in ranges(sq, crop)])
    with pytest.raises(CheckFailed, match="R10.*ranges"):
        T.check_geometry(T.LAYOUT, "NW", T.SETTINGS, train, nw)


def test_r10_scoring_in_training_mode_and_a_missed_return_to_training_mode(store, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(torch.nn.Module, "eval", lambda self: self)
        with pytest.raises(CheckFailed, match="R10"):
            run(store)
    original = torch.nn.Module.train

    def train(self, mode=True):
        return self if mode else original(self, mode)
    monkeypatch.setattr(torch.nn.Module, "train", train)
    with pytest.raises(CheckFailed, match="R10"):
        run(store)


@pytest.mark.parametrize("broken", ["every arm the same wrong input", "permuted labels",
                                    "a repeated item", "another draw",
                                    "a wrong whole-frame input"])
def test_r11_a_batch_or_frame_other_than_its_second_construction(store, monkeypatch, broken):
    if broken == "every arm the same wrong input":
        inputs = T.inputs
        monkeypatch.setattr(T, "inputs", lambda a, r, c, st: {
            z: inputs(a, r, c, st)["averaged"] for z in T.SIZES})
    elif broken == "permuted labels":
        batch = T.batch_arrays

        def permuted(*a, **k):
            x, y, d = batch(*a, **k)
            return x, np.ascontiguousarray(np.roll(y, 1, axis=0)), d
        monkeypatch.setattr(T, "batch_arrays", permuted)
    elif broken == "a repeated item":
        order = T.order
        monkeypatch.setattr(T, "order", lambda s, e, n: np.r_[order(s, e, n)[:-1],
                                                              order(s, e, n)[0]])
    elif broken == "another draw":
        draw = T.draw
        monkeypatch.setattr(T, "draw", lambda s, e, i, rg: (*draw(s, e, i, rg)[:4],
                                                            (draw(s, e, i, rg)[4] + 1) % 4))
    else:
        inputs = T.inputs

        def whole(a, r, c, st):
            out = inputs(a, r, c, st)
            if r == slice(None):
                out["3 m"][0, 0, 0] += 1.0
            return out
        monkeypatch.setattr(T, "inputs", whole)
    with pytest.raises(CheckFailed, match="R11"):
        run(store)


# the arms

def arms_from(start, opt=None):
    out = {}
    for name in D.ARMS:
        m = T.copy.deepcopy(start)
        out[name] = (m, (opt or torch.optim.AdamW)(m.parameters(), lr=1e-4, weight_decay=1e-4))
    return out


def test_the_start_is_the_near_infrared_posts_network_widened_to_15_channels():
    ref = T.build_four(0, 5, None)
    again = T.build_four(0, 5, None)
    assert all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(),
                                                  again.state_dict().values()))
    w = T.widen(ref).encoder.conv1.weight
    assert w.shape[1] == 15 and torch.equal(w[:, :4], ref.encoder.conv1.weight)
    assert not torch.count_nonzero(w[:, 4:])
    T.check_start(arms_from(T.widen(ref)), ref)


@pytest.mark.parametrize("broken", ["shared parameter", "foreign optimizer", "inactive filter",
                                    "other start", "shared buffer"])
def test_r11_at_the_start(broken):
    ref = T.build_four(0, 5, None)
    arms = arms_from(T.widen(ref))
    m, _ = arms["F3+S4"]
    if broken == "shared parameter":
        m.encoder.conv1.weight = arms["F10+S4"][0].encoder.conv1.weight
    elif broken == "foreign optimizer":
        arms["F3+S4"] = (m, torch.optim.AdamW(arms["F10+S4"][0].parameters()))
    elif broken == "inactive filter":
        with torch.no_grad():
            m.encoder.conv1.weight[0, 10, 0, 0] = 1e-3
    elif broken == "other start":
        with torch.no_grad():
            m.decoder.blocks[0].conv1[0].weight.add_(1e-6)
    else:
        m.encoder.bn1.running_mean = arms["F10"][0].encoder.bn1.running_mean
    with pytest.raises(CheckFailed, match="R11"):
        T.check_start(arms, ref)


def stepped(arms, n=1):
    x, y = torch.randn(2, 15, 32, 32), torch.randint(0, 5, (2, 32, 32))
    for _ in range(n):
        for name, (m, o) in arms.items():
            o.zero_grad()
            torch.nn.functional.cross_entropy(m(T.arm_input(x, D.ARMS[name][1])), y).backward()
            o.step()
    return arms


@pytest.mark.parametrize("broken", ["two steps", "a missing state", "another lr", "two groups",
                                    "not AdamW", "a shared state", "an inactive filter"])
def test_r11_during_training(broken):
    arms = stepped(arms_from(T.widen(T.build_four(0, 5, None))))
    T.check_state(arms, 1, T.SETTINGS)
    m, o = arms["F10+S10"]
    if broken == "two steps":
        o.step()
    elif broken == "a missing state":
        del o.state[next(iter(m.parameters()))]
    elif broken == "another lr":
        o.param_groups[0]["lr"] = 2e-4
    elif broken == "two groups":
        params = list(m.parameters())
        arms["F10+S10"] = (m, torch.optim.AdamW([{"params": params[:1]},
                                                 {"params": params[1:]}], lr=1e-4,
                                                weight_decay=1e-4))
        stepped({"F10+S10": arms["F10+S10"]})
    elif broken == "not AdamW":
        arms["F10+S10"] = (m, torch.optim.Adam(m.parameters(), lr=1e-4, weight_decay=1e-4))
        stepped({"F10+S10": arms["F10+S10"]})
    elif broken == "a shared state":
        p = next(iter(m.parameters()))
        q = next(iter(arms["F3"][0].parameters()))
        o.state[p]["exp_avg"] = arms["F3"][1].state[q]["exp_avg"]
    else:
        with torch.no_grad():
            arms["F3+S4"][0].encoder.conv1.weight[:, 12] = 1.0
    with pytest.raises(CheckFailed, match="R11"):
        T.check_state(arms, 1, T.SETTINGS)


def test_r11_inputs():
    x3 = torch.randn(2, 15, 8, 8)
    x3[:, T.MASK] = (torch.rand(2, 8, 8) < 0.5).float()
    x3[:, 4:] *= x3[:, T.MASK:T.MASK + 1]
    x10 = x3.clone()
    x10[:, :4] = torch.randn(2, 4, 8, 8)
    x = {"3 m": x3, "averaged": x10}
    T.check_inputs(x, T.arm_inputs(x))
    bad = T.arm_inputs(x)
    bad["F3+S4"] = bad["F3+S4"].clone()
    bad["F3+S4"][0, 12, 0, 0] = 0.5
    with pytest.raises(CheckFailed, match="R11"):
        T.check_inputs(x, bad)
    swapped = T.arm_inputs(x)
    swapped["F10"] = T.arm_input(x3, 4)
    with pytest.raises(CheckFailed, match="R11"):
        T.check_inputs(x, swapped)
    for change in ("uncovered", "sizes", "mask"):
        y = {z: v.clone() for z, v in x.items()}
        if change == "uncovered":
            r = torch.nonzero(y["3 m"][0, T.MASK] == 0)[0]
            y["3 m"][0, 13, r[0], r[1]] = 1.0
            y["averaged"][0, 13, r[0], r[1]] = 1.0
        elif change == "sizes":
            y["averaged"][0, 6] += 1.0
        else:
            y["3 m"][:, T.MASK] = 2.0
            y["averaged"][:, T.MASK] = 2.0
        with pytest.raises(CheckFailed, match="R11"):
            T.check_inputs(y, T.arm_inputs(y))


# R13

def quarter_fixture():
    rng = np.random.default_rng(3)
    label = rng.integers(0, 5, (16, 16)).astype(np.uint8)
    label[:2] = D.IGNORE
    label[8:, 8:] = 2
    flags = K.boundary_flags(label)
    pred = rng.integers(0, 5, (16, 16)).astype(np.uint8)
    return pred, label, flags


def counts(pred, label, flags):
    lab = torch.from_numpy(label.astype(np.int64))
    fl = torch.from_numpy(flags.astype(np.int64))
    ig = torch.full_like(lab, D.IGNORE)
    p = torch.from_numpy(pred.astype(np.int64))
    return {"quarter": T.confusion(p, lab), "boundary": T.confusion(p, torch.where(fl == 1, lab,
                                                                                   ig)),
            "interior": T.confusion(p, torch.where(fl == 0, lab, ig))}


def test_r13_the_recount_agrees_with_ignored_pixels_and_an_empty_region():
    pred, label, flags = quarter_fixture()
    got = counts(pred, label, flags)
    labelled = np.bincount(label[label != D.IGNORE], minlength=5)
    regions = (tuple(got["boundary"].sum(1)), tuple(got["interior"].sum(1)))
    T.check_confusions(got, K.quarter_confusions(pred, label, flags), labelled, regions, ("q",))
    sub = (slice(11, 16), slice(11, 16))                  # one class: no boundary pixel
    got = counts(pred[sub], label[sub], flags[sub])
    assert got["boundary"].sum() == 0 and T.share(got["boundary"]) is None
    T.check_confusions(got, K.quarter_confusions(pred[sub], label[sub], flags[sub]),
                       np.bincount(label[sub].ravel(), minlength=5), None, ("q",))


@pytest.mark.parametrize("broken", ["the wrong quarter", "a transposed matrix",
                                    "permuted classes", "the build's counts"])
def test_r13_fails_on_a_recount_that_differs(broken):
    pred, label, flags = quarter_fixture()
    got = counts(pred, label, flags)
    labelled = np.bincount(label[label != D.IGNORE], minlength=5)
    ref = K.quarter_confusions(pred, label, flags)
    regions = (tuple(got["boundary"].sum(1)), tuple(got["interior"].sum(1)))
    if broken == "the wrong quarter":
        other = np.rot90(label).copy()
        ref = K.quarter_confusions(pred, other, K.boundary_flags(other))
    elif broken == "a transposed matrix":
        got = {**got, "quarter": got["quarter"].T.copy()}
    elif broken == "permuted classes":
        perm = [1, 0, 2, 3, 4]
        got = {r: m[perm][:, perm] for r, m in got.items()}
    else:
        regions = (regions[0], (regions[1][0] + 1,) + regions[1][1:])
    with pytest.raises(CheckFailed, match="R13"):
        T.check_confusions(got, ref, labelled, regions, ("q",))


def test_r13_the_builds_boundary_counts_in_a_run(tmp_path):
    s = write_store(tmp_path / "s", tiny())
    rows = list(csv.DictReader(io.StringIO(regions(s).read_text())))
    rows[0]["interior_soil"] = str(int(rows[0]["interior_soil"]) + 1)
    regions(s).write_bytes(S.csv_bytes(list(rows[0]), rows))
    with pytest.raises(CheckFailed, match="R13"):
        run(s)
    regions(s).write_bytes(S.csv_bytes(list(rows[0]), rows[1:]))
    with pytest.raises(CheckFailed, match="R13"):
        run(s)


# a whole run

def test_a_run_trains_six_arms_from_one_batch_stream(store, tmp_path):
    rec = run(store, out_models=tmp_path / "models")
    assert rec["steps"] == SMALL.epochs * SMALL.max_batches and rec["device"] == "cpu"
    assert set(rec["evaluations"]) == {"1", "2"} and rec["recounted_matrices"] == 3 * 6 * 2 * 2
    ev = rec["evaluations"]["2"]
    assert list(ev) == list(D.ARMS)
    for name in ev:
        assert [(x["cube"], x["date"]) for x in ev[name]] == [tuple(k) for k in rec["frames"]]
        for x in ev[name]:
            q, b, i = (np.array(x[k]) for k in ("confusion", "confusion_boundary",
                                                  "confusion_interior"))
            assert np.array_equal(q.sum(1), x["labelled"]) and np.array_equal(b + i, q)
            assert x["quarter"] == "NW" and 0 <= x["share_boundary"] <= 1
    assert rec["weights"] == {} and rec["checks"]["R11"] == "passed"
    assert len({rec["history"][-1][name] for name in D.ARMS}) == 6
    norm = rec["normalization"]
    assert norm["3 m"]["mean"][4:] == norm["averaged"]["mean"][4:]
    assert norm["check"]["largest_relative_difference"] <= 1e-12
    assert rec["store_manifest_sha256"] == S.sha256(manifest(store))
    assert rec["boundary_sha256"] == S.sha256(regions(store))
    assert rec["inputs_sha256"] == S.sha256(inputs_list(store))
    assert len(rec["frames_sha256"]) == 2 and len(rec["start_sha256"]) == 64
    json.dumps(rec)


def test_smoke_runs_record_no_scores(store):
    assert set(run(store, keep_scores=False)["evaluations"].values()) == {None}


def test_r12_refuses_other_settings_outside_smoke_runs(store, tmp_path):
    with pytest.raises(CheckFailed, match="R12"):
        run(store, s=dataclasses.replace(SMALL, smoke=False))
    with pytest.raises(CheckFailed, match="R12"):
        T.run(T.LAYOUT, dataclasses.replace(T.SETTINGS, epochs=119), "NW", 0, store,
              manifest(store), inputs_list(store), weights=None, device="cpu")
    with pytest.raises(CheckFailed, match="R12"):
        T.run(tiny(), SMALL, "NW", 3, store, manifest(store), inputs_list(store),
              weights=None, device="cpu")
    with pytest.raises(CheckFailed, match="R12") as e:
        T.run(T.LAYOUT, T.SETTINGS, "NW", 0, store, manifest(store), inputs_list(store),
              regions_file=regions(store), weights="imagenet", device="cpu",
              out_models=tmp_path, log=lambda *a: None)
    assert "GPU" in str(e.value)
    with pytest.raises(CheckFailed, match="R12"):
        run(store, expect_gpu="NVIDIA A100 80GB PCIe")


def test_synthetic_frames_are_for_smoke_runs_only(store):
    f = T.synthetic_frames(tiny(), 2)
    assert not T.frame_problems(f.arrays[0], TILE)
    assert run(store, frames=f, regions_file=None)["n_frames"] == 2
    with pytest.raises(CheckFailed, match="R12"):
        T.run(T.LAYOUT, T.SETTINGS, "NW", 0, store, manifest(store), inputs_list(store),
              weights=None, device="cpu", frames=f)


def test_a_loss_that_isnt_finite_stops_the_run(store):
    f = frames_of(store)
    arrays = [{**a, "label": np.full_like(a["label"], D.IGNORE),
               "boundary": np.full_like(a["boundary"], D.IGNORE)} for a in f.arrays]
    with pytest.raises(CheckFailed, match="loss"):
        run(store, frames=T.Frames(f.keys, arrays), regions_file=None)


def near_infrared_train(monkeypatch):
    nir = W.ROOT / "posts" / "2026-11-near-infrared" / "scripts"
    monkeypatch.syspath_prepend(str(nir))
    sys.modules.pop("train", None)
    return importlib.import_module("train")


def test_scores_are_the_near_infrared_posts_metrics(monkeypatch):
    P1 = near_infrared_train(monkeypatch)
    classes = list(D.CLASSES)
    rng = np.random.default_rng(4)
    for _ in range(20):
        cm = rng.integers(0, 50, (5, 5))
        cm[rng.integers(0, 5), :] = 0 if rng.random() < 0.3 else cm[0]
        a, b = T.scores(cm, classes), P1.metrics(cm, classes)
        assert a["iou"] == b["iou"] and a["miou"] == b["miou_strict"]
    pred, true = torch.randint(0, 5, (1, 16, 16)), torch.randint(0, 5, (1, 16, 16))
    true[0, :2] = D.IGNORE
    assert np.array_equal(T.confusion(pred, true), P1.confusion(pred, true, 5))
    assert np.array_equal(T.confusion(pred[0], true[0]),
                          K.confusion(pred[0].numpy(), true[0].numpy()))


def test_build_four_is_the_near_infrared_posts_build_model(monkeypatch):
    import segmentation_models_pytorch as smp
    P1 = near_infrared_train(monkeypatch)
    unet = smp.Unet
    monkeypatch.setattr(smp, "Unet", lambda *a, **k: unet(*a, **{**k, "encoder_weights": None}))
    ours, theirs = T.build_four(2, 5, "imagenet"), P1.build_model(5, 2)
    sa, sb = ours.state_dict(), theirs.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    a, b = T.widen(T.build_four(0, 5, None)), T.widen(T.build_four(0, 5, None))
    assert T.start_sha256(a) == T.start_sha256(b)
    assert T.start_sha256(a) != T.start_sha256(T.widen(T.build_four(1, 5, None)))


def test_the_fingerprint_holds_the_optimizers_settings_and_states():
    arms = stepped(arms_from(T.widen(T.build_four(0, 5, None))))
    m, o = arms["F10+S10"]
    before = T.fingerprint(m, o)
    assert T.fingerprint(m, o) == before
    o.param_groups[0]["weight_decay"] = 0.0
    assert T.fingerprint(m, o) != before
    o.param_groups[0]["weight_decay"] = T.SETTINGS.weight_decay
    p = next(iter(m.parameters()))
    o.state[p]["step"] = o.state[p]["step"] + 1
    assert T.fingerprint(m, o) != before


# R14: the build's records

def write_build(runs, layout=None, change=None):
    layout = layout or T.LAYOUT
    runs.mkdir(parents=True, exist_ok=True)
    for n in T.BUILD_RECORDS:
        (runs / n).write_text(f"{n}\n")
    (runs / "frames.sha256").write_text("".join(f"{'0' * 64}  {n}\n" for n in layout.names()))
    code = {"posts/2026-12-pixels-or-colors/scripts/pixels_or_colors_build.py": "1" * 64}
    audit = {"plan_sha256": dict(PLAN),
             "checks": {f"R{i}": "pass" for i in range(1, 10)} | {"R14": "build part"},
             "records_sha256": {n: S.sha256(runs / n) for n in T.BUILD_RECORDS},
             "git": {"commit": "b" * 40, "clean": True}, "code_sha256": dict(code)}
    if change:
        change(audit)
    (runs / "build_audit.json").write_text(json.dumps(audit))


def test_preflight_binds_the_run_to_the_builds_records(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    with pytest.raises(CheckFailed, match="R14"):
        T.preflight(runs, PLAN, None)
    write_build(runs)
    got = T.preflight(runs, PLAN, None)
    assert got["build_audit_sha256"] == S.sha256(runs / "build_audit.json")
    assert got["frames_sha256"] == S.sha256(runs / "frames.sha256")
    assert got["boundary_sha256"] == S.sha256(runs / "boundary.csv")
    rec = {"store_manifest_sha256": got["frames_sha256"], "inputs_sha256": got["inputs_sha256"],
           "boundary_sha256": got["boundary_sha256"]}
    assert T.bound_to_build(rec, got, runs) == []
    assert T.bound_to_build({**rec, "boundary_sha256": "0" * 64}, got, runs)
    monkeypatch.setattr(T, "untracked_files", lambda paths: ["boundary.csv"])
    with pytest.raises(CheckFailed, match="commit"):
        T.preflight(runs, PLAN, {"commit": "e" * 40, "clean": True})
    (runs / "build_audit.json").write_text("{}")
    assert T.bound_to_build(rec, got, runs)


@pytest.mark.parametrize("broken", ["another plan", "a check missing", "a record changed",
                                    "a frame missing", "a frame repeated"])
def test_r14_preflight_refuses_another_build(tmp_path, broken):
    runs = tmp_path / "runs"
    changes = {
        "another plan": lambda a: a["plan_sha256"].update({"amendments.json": "0" * 64}),
        "a check missing": lambda a: a["checks"].pop("R9"),
    }
    write_build(runs, change=changes.get(broken))
    if broken == "a record changed":
        (runs / "coverage.csv").write_text("changed\n")
    elif broken.startswith("a frame"):
        names = T.LAYOUT.names()
        names = names[1:] if broken == "a frame missing" else names[:-1] + names[:1]
        (runs / "frames.sha256").write_text("".join(f"{'0' * 64}  {n}\n" for n in names))
        audit = json.loads((runs / "build_audit.json").read_text())
        audit["records_sha256"]["frames.sha256"] = S.sha256(runs / "frames.sha256")
        (runs / "build_audit.json").write_text(json.dumps(audit))
    with pytest.raises(CheckFailed, match="R14"):
        T.preflight(runs, PLAN, None)


def test_the_training_stage_hashes_every_file_it_imports():
    names = {p.name for p in T.CODE_FILES}
    assert {"pixels_or_colors_train.py", "pixels_or_colors_build.py", "pixels_or_colors_check.py",
            "pixels_or_colors_fetch.py", "pixels_or_colors_design.py", "s2_availability.py",
            "config.py", "__init__.py"} <= names
    for mod in (T, M.build, K, D, M.fetch, S):
        assert any(p.resolve() == __import__("pathlib").Path(mod.__file__).resolve()
                   for p in T.CODE_FILES)


# more negative tests

def test_r10_a_float32_statistic_other_than_the_checked_float64_cast(store):
    """Each float32 array the inputs use, changed without its float64 counterpart, stops
    R10; and the statistics can't be changed in place."""
    frames = frames_of(store)
    train, _ = T.masks(tiny(), "NW", SMALL.recess)
    stats = T.fold_stats(frames, train)
    assert T.check_stats(stats, frames, train)["largest_relative_difference"] <= 1e-12
    with pytest.raises(ValueError):
        stats["3 m"]["mean"][0] = 1.0
    for size in T.SIZES:
        for k, c in (("mean", 0), ("std", 2), ("mean", 6), ("std", 12)):
            bad = {z: dict(v) for z, v in stats.items()}
            arr = bad[size][k].copy()
            arr[c] += np.float32(0.25)
            bad[size][k] = arr
            with pytest.raises(CheckFailed, match="R10"):
                T.check_stats(bad, frames, train)
    bad = {z: dict(v) for z, v in stats.items()}
    for k in ("mean", "mean64"):
        arr = bad["averaged"][k].copy()
        arr[5] += 1.0
        bad["averaged"][k] = arr
    with pytest.raises(CheckFailed, match="R10.*differs between the two sizes"):
        T.check_stats(bad, frames, train)


def test_r13_a_prediction_slice_off_by_a_column(store, monkeypatch):
    """The production slice of the predictions moved, the labels' kept: the recount from
    the whole frame at the check's own coordinates differs."""
    real = T.confusion
    monkeypatch.setattr(T, "confusion",
                        lambda pred, true, k=T.N_CLASSES: real(torch.roll(pred, 1, 1), true, k))
    with pytest.raises(CheckFailed, match="R13"):
        run(store, regions_file=None)


def test_r13_a_common_quarter_other_than_the_folds(store, monkeypatch):
    """The production quarter moved for predictions and labels alike, and no build
    counts to compare: only the check's own geometry catches it."""
    real = T.Layout.quarters

    def moved(self):
        q = real(self)
        return {**q, "NW": (q["NW"][0] + 1, q["NW"][1])}
    monkeypatch.setattr(T.Layout, "quarters", moved)
    with pytest.raises(CheckFailed, match="R13"):
        run(store, regions_file=None)


def test_r11_a_whole_frame_input_changed_on_its_way_to_the_device(store, monkeypatch):
    """A fault after the CPU comparison is caught on the device tensors."""
    real_inputs, real_from = T.inputs, torch.from_numpy
    whole = set()

    def inputs(a, r, c, st):
        out = real_inputs(a, r, c, st)
        if r == slice(None):
            whole.update(id(v) for v in out.values())
        return out

    def from_numpy(x):
        t = real_from(x)
        if id(x) in whole:
            t = t.clone()
            t[0, 0, 0] += 1.0
        return t
    monkeypatch.setattr(T, "inputs", inputs)
    monkeypatch.setattr(torch, "from_numpy", from_numpy)
    with pytest.raises(CheckFailed, match="R11.*on the device"):
        run(store)


def test_r11_batches_fed_that_overlap(store, monkeypatch):
    """A slicing fault in the batches fed, though the permutation is right."""
    monkeypatch.setattr(T, "batch_items", lambda perm, b, n: [int(v) for v in
                                                              perm[max(b * n - 1, 0):
                                                                   max(b * n - 1, 0) + n]])
    with pytest.raises(CheckFailed, match="R11"):
        run(store)


def test_a_fold_and_seed_is_claimed_once_and_published_without_replacement(tmp_path):
    """Two simultaneous claims, one wins; a file already in place isn't replaced; staged
    weights other than their record stop the publishing."""
    import threading
    lock = tmp_path / "locks" / "counted_NW_s0.lock"
    won, lost = [], []
    gate = threading.Barrier(8)

    def attempt(i):
        gate.wait()
        try:
            T.claim(lock, {"attempt": i})
            won.append(i)
        except CheckFailed:
            lost.append(i)
    threads = [threading.Thread(target=attempt, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(won) == 1 and len(lost) == 7
    assert json.loads(lock.read_text()) == {"attempt": won[0]}
    staging, models = tmp_path / "staging", tmp_path / "models"
    staging.mkdir()
    (staging / "NW_s0_F3_ep120.pt").write_bytes(b"first")
    saved = {"F3": {"file": "NW_s0_F3_ep120.pt", "sha256": S.sha256_bytes(b"first")}}
    T.publish_models(staging, saved, models)
    assert (models / "NW_s0_F3_ep120.pt").read_bytes() == b"first" and not staging.exists()
    staging.mkdir()
    (staging / "NW_s0_F3_ep120.pt").write_bytes(b"second")
    with pytest.raises(CheckFailed, match="R14.*staged"):
        T.publish_models(staging, saved, models)
    saved = {"F3": {"file": "NW_s0_F3_ep120.pt", "sha256": S.sha256_bytes(b"second")}}
    with pytest.raises(CheckFailed, match="outputs.*exists"):
        T.publish_models(staging, saved, models)
    assert (models / "NW_s0_F3_ep120.pt").read_bytes() == b"first"
    out = tmp_path / "runs" / "NW_s0.json"
    out.parent.mkdir()
    T.publish_record(out, b"{}")
    with pytest.raises(CheckFailed, match="outputs"):
        T.publish_record(out, b'{"second": 1}')
    assert out.read_bytes() == b"{}" and [p.name for p in out.parent.iterdir()] == ["NW_s0.json"]


def main_in(tmp_path, monkeypatch, *argv):
    """main, its records and store under tmp_path, its output caught."""
    monkeypatch.setattr(T.D, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(T, "MODELS", tmp_path / "models")
    monkeypatch.setattr(T, "LOCKS", tmp_path / "locks")
    return T.main(["--fold", "NW", "--seed", "0", *argv])


def test_a_reproduction_runs_only_without_the_plan(tmp_path, monkeypatch, capsys):
    """--without-plan where the plan is present stops before anything is read."""
    if not W.PLAN_PRESENT:
        pytest.skip("needs the private plan, to be refused")
    assert main_in(tmp_path, monkeypatch, "--without-plan", "--without-git") == 2
    assert "this copy has it" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists() and not (tmp_path / "locks").exists()


# more negative tests

def test_a_record_published_into_a_folder_that_doesn_t_exist_yet(tmp_path):
    """A fresh reproduction's folder is made before the record is written."""
    out = tmp_path / "runs" / "reproduction" / "NW_s0.json"
    T.publish_record(out, b"{}")
    assert out.read_bytes() == b"{}"
    assert [p.name for p in out.parent.iterdir()] == ["NW_s0.json"]


def reproduction(monkeypatch, run):
    """main as a reproduction in a copy without the plan, its training replaced by run."""
    monkeypatch.setattr(T.B, "plan_state", lambda *a, **k: dict(T.B.ABSENT))
    monkeypatch.setattr(T, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(T, "run", run)


def stub_run(*a, out_models=None, **k):
    out_models.mkdir(parents=True)
    return {"weights": {}, "steps": 0, "gpu": "none", "seconds": 0.0}


def test_a_fresh_reproduction_publishes_its_record(tmp_path, monkeypatch):
    """End to end: no runs/reproduction/ beforehand; the record is published there and
    the claim released."""
    reproduction(monkeypatch, stub_run)
    assert main_in(tmp_path, monkeypatch, "--without-plan", "--without-git") == 0
    rec = json.loads((tmp_path / "runs" / "reproduction" / "NW_s0.json").read_text())
    assert rec["reproduction"] is True and rec["plan_sha256"] == dict(T.B.ABSENT)
    assert list((tmp_path / "locks").iterdir()) == []


def test_a_pair_published_while_a_run_waited_is_never_trained(tmp_path, monkeypatch, capsys):
    """The first invocation publishes between the second's first look and its
    claim; the second looks again under the claim and stops before training."""
    out = tmp_path / "runs" / "reproduction" / "NW_s0.json"
    real = T.claim

    def claim_after_the_first_published(path, owner):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("{}")
        real(path, owner)

    def never(*a, **k):
        raise AssertionError("trained a pair already published")

    reproduction(monkeypatch, never)
    monkeypatch.setattr(T, "claim", claim_after_the_first_published)
    assert main_in(tmp_path, monkeypatch, "--without-plan", "--without-git") == 2
    assert "published while this run waited" in capsys.readouterr().out
    assert out.read_text() == "{}" and list((tmp_path / "locks").iterdir()) == []
