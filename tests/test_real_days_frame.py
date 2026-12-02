"""The real-days post's frame script: which files it takes from the build's records, how it finds
them in the record's archives, that it writes only files with the recorded SHA-256, and that the
frame it rebuilds is the build's own store file, byte for byte. Synthetic data stand in for the
dataset and archives built in the test for the record's."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import pytest

import real_days_fixtures as F

D, B = F.modules()
import real_days_frame as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "posts" / "2026-12-real-days" / "runs"


def quiet(*_):
    pass


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The synthetic dataset, its reference tables, and the build's records and store."""
    base = tmp_path_factory.mktemp("frame")
    design = F.small_design()
    data = F.make_data(design)
    F.write_dataset(base / "den", design, data)
    refs = F.write_references(base / "refs", design, data)
    design = F.fitted(design, data)
    B.build(design, base / "den", base / "store", base / "runs", refs, git=None, log=quiet)
    archives = base / "archives"
    archives.mkdir()
    for path in sorted((base / "den").rglob("*.tif")):
        rel = path.relative_to(base / "den").as_posix()
        name = R.archive_of(rel)
        member = rel.removeprefix("planet/") if name == R.LABELS else \
            name.removesuffix(".zip") + "/" + rel.removeprefix("planet/")
        with zipfile.ZipFile(archives / name, "a") as z:
            z.write(path, member)
    place, day = R.the_frame(design, refs)
    return {"base": base, "design": design, "refs": refs, "place": place, "day": day,
            "archives": archives}


def files_of(w):
    return R.wanted(w["design"], w["place"], w["day"], w["base"] / "runs")


def store_file(w):
    return w["base"] / "store" / f"{w['place'].cube}_{w['day'].isoformat()}.npz"


def test_the_files_are_the_frames_days_and_its_label(world):
    files = files_of(world)
    days = {world["day"]} | {d for b in world["design"].blocks
                             for d in world["design"].block_days(world["day"], b)}
    kinds = {}
    for rel in files:
        p = PurePosixPath(rel)
        kinds.setdefault("label" if "labels" in p.parts else p.parent.name, set()).add(
            R.name_date(p.name))
    assert kinds == {"PF-SR": days, "PF-QA": days, "label": {world["day"]}}
    assert len(files) == 2 * 91 + 1
    zone = F.ZONES[world["place"].cube][0]
    assert {k: len(v) for k, v in R.by_archive(files).items()} == {f"planet.{zone}.zip": 182,
                                                                  "labels.zip": 1}


def test_a_missing_record_stops_it(world, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    lines = (world["base"] / "runs" / "inputs.sha256").read_text().splitlines()
    (runs / "inputs.sha256").write_text("\n".join(x for x in lines if "labels" not in x) + "\n")
    with pytest.raises(R.FetchFailed, match="not 91 PF-SR, 91 PF-QA and 1 label"):
        R.wanted(world["design"], world["place"], world["day"], runs)


def test_fetched_and_rebuilt_byte_for_byte(world, tmp_path):
    den, store = tmp_path / "den", tmp_path / "store"
    target = R.run(world["design"], den, store, world["base"] / "runs", world["refs"],
                   archives=world["archives"], log=quiet)
    assert target.read_bytes() == store_file(world).read_bytes()
    files = files_of(world)
    assert sorted(p.relative_to(den).as_posix() for p in den.rglob("*") if p.is_file()) == \
        sorted(files)
    assert all(sha((den / r).read_bytes()) == h for r, h in files.items())
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".store")]
    again = R.run(world["design"], den, store, world["base"] / "runs", world["refs"],
                  archives=tmp_path / "nowhere", log=quiet)
    assert again == target and target.read_bytes() == store_file(world).read_bytes()


def test_listing_writes_nothing(world, tmp_path):
    shown = []
    assert R.run(world["design"], tmp_path / "den", tmp_path / "store", world["base"] / "runs",
                 world["refs"], archives=world["archives"], listing=True,
                 log=shown.append) is None
    assert not (tmp_path / "den").exists() and not (tmp_path / "store").exists()
    assert shown[-1] == "183 files found"


def test_a_different_file_in_the_archive_is_not_written(world, tmp_path):
    files = files_of(world)
    rel = next(r for r in files if "PF-QA" in r)
    bad = tmp_path / "archives"
    shutil.copytree(world["archives"], bad)
    name = R.archive_of(rel)
    with zipfile.ZipFile(world["archives"] / name) as z, \
            zipfile.ZipFile(bad / name, "w") as out:
        for m in z.infolist():
            data = z.read(m)
            out.writestr(m, b"changed" if m.filename.endswith(rel.removeprefix("planet/"))
                         else data)
    with pytest.raises(R.FetchFailed, match="not the recorded"):
        R.run(world["design"], tmp_path / "den", tmp_path / "store", world["base"] / "runs",
              world["refs"], archives=bad, log=quiet)
    assert not (tmp_path / "den" / rel).exists() and not (tmp_path / "store").exists()


@pytest.mark.parametrize("extra", [None, "copy/"])
def test_none_or_two_matches_stop_it(world, tmp_path, extra):
    files = files_of(world)
    rel = next(r for r in files if "labels" in r)
    with zipfile.ZipFile(world["archives"] / R.LABELS) as z:
        members = {m.filename: z.read(m) for m in z.infolist()}
    tail = rel.removeprefix("planet/labels/")
    kept = {k: v for k, v in members.items() if not k.endswith(tail)} if extra is None else \
        members | {extra + tail: members["labels/" + tail]}
    bad = tmp_path / "archives"
    shutil.copytree(world["archives"], bad)
    with zipfile.ZipFile(bad / R.LABELS, "w") as z:
        for k, v in kept.items():
            z.writestr(k, v)
    with pytest.raises(R.FetchFailed, match="matches in the archive"):
        R.run(world["design"], tmp_path / "den", tmp_path / "store", world["base"] / "runs",
              world["refs"], archives=bad, log=quiet)


def test_a_file_in_place_with_another_sha256_stops_it(world, tmp_path):
    files = files_of(world)
    rel = sorted(files)[0]
    (tmp_path / "den" / rel).parent.mkdir(parents=True)
    (tmp_path / "den" / rel).write_bytes(b"something else")
    with pytest.raises(R.FetchFailed, match="left as it is"):
        R.run(world["design"], tmp_path / "den", tmp_path / "store", world["base"] / "runs",
              world["refs"], archives=world["archives"], log=quiet)
    assert (tmp_path / "den" / rel).read_bytes() == b"something else"


def test_a_store_file_in_place_with_another_sha256_stops_it(world, tmp_path):
    target = tmp_path / "store" / store_file(world).name
    target.parent.mkdir()
    target.write_bytes(b"something else")
    with pytest.raises(R.FetchFailed, match="left as it is"):
        R.run(world["design"], tmp_path / "den", tmp_path / "store", world["base"] / "runs",
              world["refs"], archives=world["archives"], log=quiet)
    assert target.read_bytes() == b"something else"


def test_a_rebuild_that_differs_from_the_list_is_not_kept(world, tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(world["base"] / "runs", runs)
    name = store_file(world).name
    text = (runs / "composites.sha256").read_text()
    (runs / "composites.sha256").write_text(text.replace(sha(store_file(world).read_bytes()),
                                                         "0" * 64))
    with pytest.raises(R.FetchFailed, match=f"the rebuilt {name}"):
        R.run(world["design"], tmp_path / "den", tmp_path / "store", runs, world["refs"],
              archives=world["archives"], log=quiet)
    assert not (tmp_path / "store" / name).exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".store")]


def test_the_rebuild_reads_only_the_recorded_bytes(world, tmp_path):
    den = tmp_path / "den"
    files = files_of(world)
    R.fetch_all(files, world["place"].cube, den, world["archives"], log=quiet)
    rel = next(r for r in files if "PF-SR" in r and R.name_date(r) != world["day"])
    other = next(r for r in files if "PF-SR" in r and r != rel and
                 R.name_date(r) != world["day"])
    (den / rel).write_bytes((den / other).read_bytes())
    with pytest.raises(R.FetchFailed, match="read bytes other than those recorded"):
        R.rebuild(world["design"], world["place"], world["day"], files, den, tmp_path / "store",
                  world["base"] / "runs", world["refs"], log=quiet)


@pytest.mark.skipif(not (RUNS / "inputs.sha256").exists(), reason="the run's records")
def test_the_committed_records_name_renshous_frame():
    place, day = R.the_frame()
    assert (place.name, day.isoformat()) == ("Renshou", "2019-12-01")
    files = R.wanted(D.DESIGN, place, day)
    assert {k: len(v) for k, v in R.by_archive(files).items()} == {"planet.48N.zip": 182,
                                                                  "labels.zip": 1}
    record = json.loads((D.POST / "figures" / "figures.json").read_text())["frame"]
    assert R.listed(RUNS, f"{place.cube}_{day.isoformat()}.npz") == record["sha256"]
