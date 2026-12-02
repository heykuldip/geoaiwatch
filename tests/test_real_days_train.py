"""The real-days post's training run: the geometry and draws against the near-infrared post's,
normalization from training pixels only, and R8 to R10 failing on broken arms and inputs. Models
are built without ImageNet weights, on small synthetic frames, on the CPU, also where a GPU is
visible, as on some login nodes."""
from __future__ import annotations

import dataclasses
import datetime as dt
import importlib
import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

import real_days_fixtures as F  # noqa: E402

D, B = F.modules()
T = importlib.import_module("real_days_train")

TILE, Q = 128, 64
SMALL = T.Settings(recess=8, crop=32, crops_per_frame=2, batch=2, batches_per_epoch=2, epochs=2,
                   eval_epochs=(1, 2), max_batches=2, smoke=True)


def tiny_design():
    d = dataclasses.replace(D.DESIGN, places=D.DESIGN.places[:1],
                            label_dates=(dt.date(2018, 4, 1), dt.date(2018, 5, 1)), tile=TILE,
                            quarter=Q, quarters=(("NW", 0, 0), ("NE", 0, Q), ("SW", Q, 0),
                                                 ("SE", Q, Q)))
    return dataclasses.replace(d, n_frames=2)


def write_store(folder, design, seed=0, empty_block=None):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for p in design.places:
        for day in design.label_dates:
            masks = (rng.random((3, TILE, TILE)) < 0.8).astype(np.uint8)
            if empty_block is not None:
                masks[empty_block] = 0
            comp = rng.integers(100, 5000, (12, TILE, TILE)).astype(np.float32)
            comp *= np.repeat(masks, 4, axis=0)
            label = rng.integers(0, 5, (TILE, TILE)).astype(np.int16)
            label[0, :3] = D.IGNORE
            arrays = {"label_sr": rng.integers(1, 9000, (4, TILE, TILE)).astype(np.int16),
                      "composites": comp, "masks": masks, "label": label}
            name = f"{p.cube}_{day.isoformat()}.npz"
            B.save_frame(folder / name, arrays)
            lines.append(f"{B.sha256(folder / name)}  {name}")
    records(folder).mkdir(parents=True, exist_ok=True)
    manifest(folder).write_text("\n".join(lines) + "\n")
    inputs(folder).write_text("")
    return folder


def records(store):
    """The run's records, beside the store, as runs/ is beside data/real-days/."""
    return store.parent / f"{store.name}_runs"


def manifest(store):
    return records(store) / "composites.sha256"


def inputs(store):
    return records(store) / "inputs.sha256"


@pytest.fixture
def store(tmp_path):
    return write_store(tmp_path / "store", tiny_design())


def run(store, s=SMALL, design=None, **kw):
    return T.run(design or tiny_design(), s, "NW", 0, store, manifest(store),
                 inputs(store), weights=None, device="cpu", log=lambda *a: None, **kw)


# geometry and draws

@pytest.mark.parametrize("fold", D.FOLDS)
def test_squares_masks_and_draws_are_the_near_infrared_posts(fold):
    from geoaiwatch import folds
    assert T.squares(D.DESIGN, fold, D.RECESS) == folds.train_blocks(fold)
    train, test = T.masks(D.DESIGN, fold, D.RECESS)
    assert np.array_equal(train, folds.TRAIN_MASKS[fold])
    assert np.array_equal(test, folds.TEST_MASKS[fold])
    sq = T.squares(D.DESIGN, fold, D.RECESS)
    for item in (0, 5, 671):
        r, c, *_ = T.draw(1, 7, item, sq, D.CROP)
        rng = np.random.default_rng((1, 7, item))
        assert (r, c) == folds.train_crop_origin(fold, rng, D.CROP)


def test_draws_change_each_epoch_and_repeat_with_the_seed():
    sq = T.squares(D.DESIGN, "NW", D.RECESS)
    a = [T.draw(0, 1, i, sq, D.CROP) for i in range(50)]
    assert a == [T.draw(0, 1, i, sq, D.CROP) for i in range(50)]
    assert a != [T.draw(0, 2, i, sq, D.CROP) for i in range(50)]
    assert a != [T.draw(1, 1, i, sq, D.CROP) for i in range(50)]
    assert not np.array_equal(T.order(0, 1, 672), T.order(0, 2, 672))
    assert sorted(T.order(0, 1, 672)) == list(range(672))


# inputs and normalization

def test_the_store_is_read_in_the_networks_channel_order(store):
    f = T.load_frames(tiny_design(), store, manifest(store), log=lambda *a: None)
    a = B.load_frame(store / f"{f.keys[0][0]}_{f.keys[0][1]}.npz")
    x = f.x[0]
    assert np.array_equal(x[:4], a["label_sr"][[2, 1, 0, 3]].astype(np.float32) / 10000)
    for b in range(3):
        assert np.array_equal(x[4 + 5 * b: 8 + 5 * b], a["composites"][4 * b: 4 * b + 4] / 10000)
        assert np.array_equal(x[8 + 5 * b], a["masks"][b])


def test_the_store_is_refused_when_a_file_changes(store):
    name = sorted(p for p in store.iterdir() if p.suffix == ".npz")[0]
    raw = bytearray(name.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    name.write_bytes(bytes(raw))
    with pytest.raises(B.CheckFailed, match="store"):
        T.load_frames(tiny_design(), store, manifest(store), log=lambda *a: None)


def test_normalization_reads_training_pixels_only(store):
    d = tiny_design()
    f = T.load_frames(d, store, manifest(store), log=lambda *a: None)
    train, test = T.masks(d, "NW", 8)
    m0 = T.fold_stats(f, train)
    x = f.x[0].copy()
    x[:, ~train] += 7.0                                   # the held-out quarter and the recess
    f.x[0] = x
    m1 = T.fold_stats(f, train)
    assert all(np.array_equal(a, b) for a, b in zip(m0, m1))
    x = f.x[0].copy()
    r, c = np.argwhere(train & (x[8] == 0))[0]
    x[4, r, c] += 1.0                                     # an uncovered training pixel
    f.x[0] = x
    assert np.array_equal(T.fold_stats(f, train)[0], m0[0])
    r, c = np.argwhere(train & (x[8] == 1))[0]
    x[4, r, c] += 1.0                                     # a covered one
    f.x[0] = x
    assert not np.array_equal(T.fold_stats(f, train)[0], m0[0])


def test_normalization_stops_without_support(tmp_path):
    s = write_store(tmp_path / "s", tiny_design(), empty_block=1)
    f = T.load_frames(tiny_design(), s, manifest(s), log=lambda *a: None)
    with pytest.raises(B.CheckFailed, match="R8"):
        T.fold_stats(f, T.masks(tiny_design(), "NW", 8)[0])


def test_uncovered_bands_are_0_after_normalization(store):
    f = T.load_frames(tiny_design(), store, manifest(store), log=lambda *a: None)
    mean, std, _ = T.fold_stats(f, T.masks(tiny_design(), "NW", 8)[0])
    n = T.normalize(f.x[0], mean, std)
    for b in range(3):
        off = f.x[0][8 + 5 * b] == 0
        assert not n[4 + 5 * b: 8 + 5 * b][:, off].any()
        assert np.array_equal(n[8 + 5 * b], f.x[0][8 + 5 * b])


def test_r8_a_crop_outside_the_training_squares(store):
    d = tiny_design()
    f = T.load_frames(d, store, manifest(store), log=lambda *a: None)
    train, _ = T.masks(d, "NW", 8)
    mean, std, _ = T.fold_stats(f, train)
    bad = [(0, 40, 0, 40)] * 3                            # inside the held-out quarter
    with pytest.raises(B.CheckFailed, match="R8"):
        T.batch_arrays(f, [0, 1], 0, 1, bad, ([lab for lab in f.label], train), mean, std, SMALL)


# the arms

def arms_from(start):
    out = {}
    for name, _ in D.ARMS:
        m = T.copy.deepcopy(start)
        out[name] = (m, torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4))
    return out


def test_the_start_is_the_near_infrared_posts_network_widened():
    ref = T.build_four(0, 5, None)
    again = T.build_four(0, 5, None)
    assert all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(),
                                                  again.state_dict().values()))
    w = T.widen(ref).encoder.conv1.weight
    assert w.shape[1] == 19 and torch.equal(w[:, :4], ref.encoder.conv1.weight)
    assert not torch.count_nonzero(w[:, 4:])
    T.check_start(arms_from(T.widen(ref)), ref)


@pytest.mark.parametrize("broken", ["shared parameter", "foreign optimizer", "history filter",
                                    "other start"])
def test_r9_at_the_start(broken):
    ref = T.build_four(0, 5, None)
    arms = arms_from(T.widen(ref))
    m, _ = arms["h30"]
    if broken == "shared parameter":
        m.encoder.conv1.weight = arms["h60"][0].encoder.conv1.weight
    elif broken == "foreign optimizer":
        arms["h30"] = (m, torch.optim.AdamW(arms["h60"][0].parameters()))
    elif broken == "history filter":
        with torch.no_grad():
            m.encoder.conv1.weight[0, 10, 0, 0] = 1e-3
    else:
        with torch.no_grad():
            m.decoder.blocks[0].conv1[0].weight.add_(1e-6)
    with pytest.raises(B.CheckFailed, match="R9"):
        T.check_start(arms, ref)


def test_r9_two_steps_in_one_batch_and_a_nonzero_inactive_filter():
    arms = arms_from(T.widen(T.build_four(0, 5, None)))
    x = torch.randn(2, 19, 64, 64)
    y = torch.randint(0, 5, (2, 64, 64))
    for name, (m, o) in arms.items():
        o.zero_grad()
        torch.nn.functional.cross_entropy(m(T.arm_input(x, dict(D.ARMS)[name])), y).backward()
        o.step()
    T.check_state(arms, 1)
    m, o = arms["baseline"]
    o.step()
    with pytest.raises(B.CheckFailed, match="R9"):
        T.check_state(arms, 1)
    arms = arms_from(T.widen(T.build_four(0, 5, None)))
    with torch.no_grad():
        arms["h60"][0].encoder.conv1.weight[:, 15] = 1.0
    with pytest.raises(B.CheckFailed, match="R9"):
        T.check_state(arms, 0)


def test_r9_inputs():
    x = torch.randn(2, 19, 8, 8)
    for b in range(3):
        x[:, 8 + 5 * b] = (torch.rand(2, 8, 8) < 0.5).float()
        x[:, 4 + 5 * b: 8 + 5 * b] *= x[:, 8 + 5 * b: 9 + 5 * b]
    ax = {name: T.arm_input(x, k) for name, k in D.ARMS}
    T.check_inputs(x, ax)
    bad = dict(ax)
    bad["h30"] = ax["h30"].clone()
    bad["h30"][0, 12, 0, 0] = 0.5
    with pytest.raises(B.CheckFailed, match="R9"):
        T.check_inputs(x, bad)
    x2 = x.clone()
    r = torch.nonzero(x2[0, 8] == 0)[0]
    x2[0, 4, r[0], r[1]] = 1.0
    with pytest.raises(B.CheckFailed, match="R9"):
        T.check_inputs(x2, {name: T.arm_input(x2, k) for name, k in D.ARMS})


# a whole run, and scoring

def test_a_run_trains_four_arms_from_one_batch_stream(store, tmp_path):
    rec = run(store, out_models=tmp_path / "models")
    assert rec["steps"] == SMALL.epochs * SMALL.max_batches and rec["device"] == "cpu"
    assert all(h["seconds"] >= 0 and "scoring_seconds" in h for h in rec["history"])
    assert set(rec["evaluations"]) == {"1", "2"}
    ev = rec["evaluations"]["2"]
    assert set(ev) == {name for name, _ in D.ARMS}
    for name in ev:
        assert [(x["cube"], x["date"]) for x in ev[name]] == [tuple(k) for k in rec["frames"]]
        for x in ev[name]:
            assert np.array(x["confusion"]).sum() == x["labelled"] > 0
    assert rec["weights"] == {} and rec["checks"] == {"R8": "passed", "R9": "passed",
                                                      "R10": "passed"}
    losses = [rec["history"][-1][name] for name, _ in D.ARMS]
    assert len(set(losses)) == 4                          # the arms differ once trained


def test_r8_scoring_in_training_mode_is_caught(store, monkeypatch):
    monkeypatch.setattr(torch.nn.Module, "eval", lambda self: self)
    with pytest.raises(B.CheckFailed, match="R8"):
        run(store)


def test_smoke_runs_record_no_scores(store):
    assert set(run(store, keep_scores=False)["evaluations"].values()) == {None}


def test_r10_refuses_other_settings_outside_smoke_runs(store):
    with pytest.raises(B.CheckFailed, match="R10"):
        run(store, s=dataclasses.replace(SMALL, smoke=False))
    with pytest.raises(B.CheckFailed, match="R10"):
        T.run(D.DESIGN, dataclasses.replace(T.SETTINGS, epochs=119), "NW", 0, store,
              manifest(store), inputs(store), weights=None, device="cpu")
    with pytest.raises(B.CheckFailed, match="R10"):
        T.run(tiny_design(), SMALL, "NW", 3, store, manifest(store),
              inputs(store), weights=None, device="cpu")


def test_scores_are_the_near_infrared_posts_metrics(monkeypatch):
    nir = F.ROOT / "posts" / "2026-11-near-infrared" / "scripts"
    monkeypatch.syspath_prepend(str(nir))
    sys.modules.pop("train", None)
    P1 = importlib.import_module("train")
    classes = list(D.DESIGN.classes)
    rng = np.random.default_rng(4)
    for _ in range(20):
        cm = rng.integers(0, 50, (5, 5))
        cm[rng.integers(0, 5), :] = 0 if rng.random() < 0.3 else cm[0]
        a, b = T.scores(cm, classes), P1.metrics(cm, classes)
        assert a["iou"] == b["iou"] and a["miou"] == b["miou_strict"]
        assert a["confusion_rate"] == b["confusion_rate"]
    pred, true = torch.randint(0, 5, (1, 16, 16)), torch.randint(0, 5, (1, 16, 16))
    true[0, :2] = D.IGNORE
    assert np.array_equal(T.confusion(pred, true, 5), P1.confusion(pred, true, 5))


def test_synthetic_frames_are_for_smoke_runs_only(store):
    f = T.synthetic_frames(tiny_design(), 2)
    assert run(store, frames=f)["n_frames"] == 2
    with pytest.raises(B.CheckFailed, match="R10"):
        T.run(D.DESIGN, T.SETTINGS, "NW", 0, store, manifest(store),
              inputs(store), weights=None, device="cpu", frames=f)


# after review P3-E1

def test_the_store_holds_only_the_listed_frames_and_masks_of_0_and_1(store, tmp_path):
    d = tiny_design()
    (store / "extra.npz").write_bytes(b"x")
    with pytest.raises(B.CheckFailed, match="store"):
        T.load_frames(d, store, manifest(store), log=lambda *a: None)
    s = write_store(tmp_path / "s2", d)
    name = sorted(p for p in s.iterdir())[0]
    a = B.load_frame(name)
    a["masks"][0, 0, 0] = 2
    a["composites"][:4, 0, 0] = 100.0
    name.unlink()
    B.save_frame(name, a)
    manifest(s).write_text("".join(f"{B.sha256(p)}  {p.name}\n" for p in sorted(s.iterdir())))
    with pytest.raises(B.CheckFailed, match="store"):
        T.load_frames(d, s, manifest(s), log=lambda *a: None)


def test_r9_a_mask_other_than_0_and_1_in_an_input():
    x = torch.zeros(1, 19, 4, 4)
    x[:, 8] = 2.0
    with pytest.raises(B.CheckFailed, match="R9"):
        T.check_inputs(x, {name: T.arm_input(x, k) for name, k in D.ARMS})


def test_r10_a_run_that_counts_needs_a_gpu_imagenet_and_a_folder_for_weights(store, tmp_path):
    counted = dataclasses.replace(T.SETTINGS)
    with pytest.raises(B.CheckFailed, match="R10") as e:
        T.run(D.DESIGN, counted, "NW", 0, store, manifest(store), inputs(store),
              weights="imagenet", device="cpu", out_models=tmp_path, log=lambda *a: None)
    assert "GPU" in str(e.value)
    with pytest.raises(B.CheckFailed, match="R10"):
        run(store, expect_gpu="NVIDIA H100 80GB HBM3")


def stepped_arms():
    arms = arms_from(T.widen(T.build_four(0, 5, None)))
    x, y = torch.randn(2, 19, 32, 32), torch.randint(0, 5, (2, 32, 32))
    for name, (m, o) in arms.items():
        o.zero_grad()
        torch.nn.functional.cross_entropy(m(T.arm_input(x, dict(D.ARMS)[name])), y).backward()
        o.step()
    return arms


def test_r9_every_parameter_has_its_state_and_the_runs_settings():
    arms = stepped_arms()
    T.check_state(arms, 1, T.SETTINGS)
    m, o = arms["h30"]
    del o.state[next(iter(m.parameters()))]
    with pytest.raises(B.CheckFailed, match="R9"):
        T.check_state(arms, 1)
    arms = stepped_arms()
    arms["h60"][1].param_groups[0]["lr"] = 2e-4
    with pytest.raises(B.CheckFailed, match="R9"):
        T.check_state(arms, 1, T.SETTINGS)


def test_r8_the_fingerprint_holds_the_optimizers_settings_and_states():
    arms = stepped_arms()
    m, o = arms["h90"]
    before = T.fingerprint(m, o)
    assert T.fingerprint(m, o) == before
    o.param_groups[0]["weight_decay"] = 0.0
    assert T.fingerprint(m, o) != before
    o.param_groups[0]["weight_decay"] = T.SETTINGS.weight_decay
    p = next(iter(m.parameters()))
    o.state[p]["step"] = o.state[p]["step"] + 1
    assert T.fingerprint(m, o) != before


def test_the_start_is_recorded_by_seed():
    a, b = T.widen(T.build_four(0, 5, None)), T.widen(T.build_four(0, 5, None))
    assert T.start_sha256(a) == T.start_sha256(b)
    assert T.start_sha256(a) != T.start_sha256(T.widen(T.build_four(1, 5, None)))


def test_build_four_is_the_near_infrared_posts_build_model(monkeypatch):
    import segmentation_models_pytorch as smp
    nir = F.ROOT / "posts" / "2026-11-near-infrared" / "scripts"
    monkeypatch.syspath_prepend(str(nir))
    sys.modules.pop("train", None)
    P1 = importlib.import_module("train")
    unet = smp.Unet
    monkeypatch.setattr(smp, "Unet", lambda *a, **k: unet(*a, **{**k, "encoder_weights": None}))
    ours, theirs = T.build_four(2, 5, "imagenet"), P1.build_model(5, 2)
    sa, sb = ours.state_dict(), theirs.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_a_loss_that_isnt_finite_stops_the_run(store):
    d = tiny_design()
    f = T.load_frames(d, store, manifest(store), log=lambda *a: None)
    f = T.Frames(f.keys, f.x, [np.full_like(lab, D.IGNORE) for lab in f.label])
    with pytest.raises(B.CheckFailed, match="loss"):
        run(store, frames=f)


def test_the_run_records_the_manifest_it_checked_and_the_start(store):
    rec = run(store, keep_scores=False)
    assert rec["store_manifest_sha256"] == B.sha256(manifest(store))
    assert rec["inputs_sha256"] == B.sha256(inputs(store))
    assert len(rec["start_sha256"]) == 64


def write_build_records(runs, plan, checks=None):
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "composites.sha256").write_text("a  b.npz\n")
    (runs / "inputs.sha256").write_text("c  d.tif\n")
    audit = {"composites_sha256": B.sha256(runs / "composites.sha256"),
             "inputs_sha256": B.sha256(runs / "inputs.sha256"), "plan": plan,
             "checks": checks or {f"R{i}": "passed" for i in range(1, 8)},
             "code": {"commit": "f" * 40, "clean": True,
                      "files": B.code_hashes(B.CODE_FILES)}}
    (runs / "composite_audit.json").write_text(json.dumps(audit))


def test_preflight_before_a_run_that_counts(tmp_path, monkeypatch):
    plan = {"plan": D.PLAN_SHA256, "amendments": D.AMENDMENTS_SHA256}
    runs = tmp_path / "runs"
    with pytest.raises(B.CheckFailed, match="R12"):
        T.preflight(runs, plan, None, False)
    write_build_records(runs, plan)
    assert T.preflight(runs, plan, None, False)["commit"] == "f" * 40
    absent = {"plan": "absent", "amendments": "absent"}
    with pytest.raises(B.CheckFailed, match="plan"):
        T.preflight(runs, absent, None, False)
    with pytest.raises(B.CheckFailed, match="R12"):
        T.preflight(runs, absent, None, True)
    monkeypatch.setattr(B, "untracked", lambda paths: ["composites.sha256"])
    with pytest.raises(B.CheckFailed, match="commit"):
        T.preflight(runs, plan, {"commit": "e" * 40, "clean": True}, False)
    monkeypatch.setattr(B, "untracked", lambda paths: [])
    (runs / "inputs.sha256").write_text("changed\n")
    with pytest.raises(B.CheckFailed, match="R12"):
        T.preflight(runs, plan, {"commit": "e" * 40, "clean": True}, False)
    write_build_records(runs, plan, checks={"R1": "passed"})
    with pytest.raises(B.CheckFailed, match="R12"):
        T.preflight(runs, plan, None, False)


# after round 2 of review P3-E1

def test_preflight_returns_the_builds_identity_and_refuses_an_incomplete_or_other_build(
        tmp_path, monkeypatch):
    plan = {"plan": D.PLAN_SHA256, "amendments": D.AMENDMENTS_SHA256}
    runs = tmp_path / "runs"
    write_build_records(runs, plan)
    got = T.preflight(runs, plan, None, False)
    assert got == {"composite_audit_sha256": B.sha256(runs / "composite_audit.json"),
                   "commit": "f" * 40, "files": B.code_hashes(B.CODE_FILES),
                   "composites_sha256": B.sha256(runs / "composites.sha256"),
                   "inputs_sha256": B.sha256(runs / "inputs.sha256")}
    monkeypatch.setattr(B, "untracked", lambda paths: [])
    state = {"commit": "e" * 40, "clean": True}
    for change in (lambda c: c.update(files={"unrelated.py": "0" * 64}),
                   lambda c: c["files"].update({"posts/2026-12-real-days/scripts/"
                                                "real_days_design.py": "1" * 64}),
                   lambda c: c.pop("commit"), lambda c: c.update(clean=False)):
        write_build_records(runs, plan)
        p = runs / "composite_audit.json"
        audit = json.loads(p.read_text())
        change(audit["code"])
        p.write_text(json.dumps(audit))
        with pytest.raises(B.CheckFailed, match="R12"):
            T.preflight(runs, plan, state, False)


def test_a_run_is_bound_to_the_build_it_checked(tmp_path):
    plan = {"plan": D.PLAN_SHA256, "amendments": D.AMENDMENTS_SHA256}
    runs = tmp_path / "runs"
    write_build_records(runs, plan)
    build = T.preflight(runs, plan, None, False)
    rec = {"store_manifest_sha256": build["composites_sha256"],
           "inputs_sha256": build["inputs_sha256"]}
    assert T.bound_to_build(rec, build, runs) == []
    assert T.bound_to_build({**rec, "inputs_sha256": "0" * 64}, build, runs)
    (runs / "composite_audit.json").write_text("{}")
    assert T.bound_to_build(rec, build, runs)
