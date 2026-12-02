"""Fetch figure 1's inputs from the DynamicEarthNet record at TUM and rebuild its store file.

    python posts/2026-12-real-days/scripts/real_days_frame.py --list   # what it would fetch
    python posts/2026-12-real-days/scripts/real_days_frame.py          # fetch, then rebuild

The frame is the one the figures' rule picks from the gap-filling post's windows.csv. Its PF-SR
and PF-QA files for the label date and the 90 days before, and its label, are read from inside
the record's zip archives over FTP with the near-infrared post's reader, or from archives in a
folder (--archives). Each is checked against the SHA-256 that runs/inputs.sha256 records before
it is written under DEN_HOME, at the path recorded there. A file already in place with the
recorded SHA-256 is not fetched again; one with another SHA-256 stops the script. The frame is
then rebuilt by the build's own functions, with checks R3 to R7, and its store file is kept only
if its SHA-256 is the one runs/composites.sha256 lists. The data are CC BY-SA 4.0 (Toker et al.,
2022; https://mediatum.ub.tum.de/1650201).
"""
from __future__ import annotations

import argparse
import datetime as dt
import ftplib
import hashlib
import io
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_days_build as B  # noqa: E402
import real_days_design as D  # noqa: E402
import real_days_figures as G  # noqa: E402
from geoaiwatch import config  # noqa: E402

sys.path.insert(0, str(D.POST.parent / "2026-11-near-infrared" / "scripts"))
import fetch_frame  # noqa: E402

PRODUCTS = ("PF-SR", "PF-QA")
ZONE = re.compile(r"\d{2}[NS]")
DATE = re.compile(r"(\d{4})[-_](\d{2})[-_](\d{2})$")
LABELS = "labels.zip"


class FetchFailed(RuntimeError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def the_frame(design=D.DESIGN, refs: dict = D.REFERENCES) -> tuple:
    """Figure 1's place and label date, by the figures' rule."""
    rows, _ = B.references(design, {k: refs[k] for k in ("windows", "block_coverage",
                                                         "label_cells")})
    place, day, _ = G.pick_frame(design, rows["windows"])
    return place, day


def name_date(name: str) -> dt.date | None:
    m = DATE.search(PurePosixPath(name).stem)
    return dt.date(*map(int, m.groups())) if m else None


def key_part(parts, cube: str) -> int:
    """The index of the path's segment naming the cube, with or without its zone."""
    return next(i for i, s in enumerate(parts) if config.strip_zone(s) == cube)


def wanted(design, place, day: dt.date, runs: Path = D.RUNS) -> dict:
    """The frame's files, {path under DEN_HOME: recorded SHA-256}: PF-SR and PF-QA for the label
    date and each day of the blocks, and the label."""
    days = {day} | {d for b in design.blocks for d in design.block_days(day, b)}
    files, found = {}, {"PF-SR": set(), "PF-QA": set(), "label": set()}
    for line in (Path(runs) / "inputs.sha256").read_text().splitlines():
        digest, _, rel = line.partition("  ")
        p = PurePosixPath(rel)
        if not any(config.strip_zone(s) == place.cube for s in p.parts):
            continue
        d = name_date(p.name)
        kind = "label" if "labels" in p.parts else p.parent.name
        if kind == "label" and d == day or kind in PRODUCTS and d in days:
            files[rel] = digest
            found[kind].add(d)
    want = {"PF-SR": days, "PF-QA": days, "label": {day}}
    count = {k: len(v) for k, v in found.items()}
    if found != want or len(files) != 2 * len(days) + 1:
        raise FetchFailed(f"{place.cube} {day}: inputs.sha256 gives {count} files, not "
                          f"{len(days)} PF-SR, {len(days)} PF-QA and 1 label")
    return files


def archive_of(rel: str) -> str:
    """planet.<zone>.zip for an image, labels.zip for a label."""
    parts = PurePosixPath(rel).parts
    if "labels" in parts:
        return LABELS
    zones = [s for s in parts if ZONE.fullmatch(s)]
    if len(zones) != 1:
        raise FetchFailed(f"{rel}: no single zone in its path")
    return f"planet.{zones[0]}.zip"


def by_archive(files: dict) -> dict:
    out = {}
    for rel, digest in files.items():
        out.setdefault(archive_of(rel), {})[rel] = digest
    return out


def missing(files: dict, dest: Path, log=print) -> dict:
    """The files not yet under dest; a file there with another SHA-256 stops the fetch."""
    todo, kept = {}, 0
    for rel, digest in files.items():
        p = Path(dest) / rel
        if not p.exists():
            todo[rel] = digest
            continue
        got = sha256(p.read_bytes())
        if got != digest:
            raise FetchFailed(f"{p} has SHA-256 {got}, not the recorded {digest}; left as it is")
        kept += 1
    if kept:
        log(f"{kept} files already under {dest}, each with the recorded SHA-256")
    return todo


def fetch(archive, files: dict, cube: str, dest: Path, listing: bool = False,
          log=print) -> list:
    """Read the files from an open zip archive, any seekable binary file, into dest. Each is
    found by its path from the cube's folder on, checked against its SHA-256, then written."""
    written = []
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if not m.is_dir()]
        for rel, digest in sorted(files.items()):
            parts = PurePosixPath(rel).parts
            tail = parts[key_part(parts, cube):]
            hits = [m for m in members if PurePosixPath(m.filename).parts[-len(tail):] == tail]
            if len(hits) != 1:
                raise FetchFailed(f"{'/'.join(tail)}: {len(hits)} matches in the archive")
            out = Path(dest) / rel
            if listing:
                log(f"{hits[0].filename}, {hits[0].file_size / 2**20:.1f} MB -> {out}")
                continue
            data = z.read(hits[0])
            got = sha256(data)
            if got != digest:
                raise FetchFailed(f"{hits[0].filename}: SHA-256 {got}, not the recorded {digest}")
            out.parent.mkdir(parents=True, exist_ok=True)
            part = out.with_name(out.name + ".part")
            part.write_bytes(data)
            part.replace(out)
            written.append(out)
    return written


def fetch_all(files: dict, cube: str, dest: Path, archives: Path | None = None,
              host: str = fetch_frame.HOST, port: int = 21, listing: bool = False,
              log=print) -> list:
    """Each archive's files, from a folder of archives or over FTP."""
    written = []
    groups = by_archive(files)
    if archives is not None:
        for name, group in groups.items():
            with open(Path(archives) / name, "rb") as f:
                written += fetch(f, group, cube, dest, listing, log)
        return written
    ftp = ftplib.FTP()
    ftp.connect(host, port, timeout=60)
    ftp.login(fetch_frame.LOGIN, fetch_frame.LOGIN)
    try:
        for name, group in groups.items():
            log(f"{name}: {len(group)} files")
            with io.BufferedReader(fetch_frame.FTPRange(ftp, name), 1 << 20) as f:
                written += fetch(f, group, cube, dest, listing, log)
    finally:
        try:
            ftp.quit()
        except ftplib.all_errors:
            ftp.close()
    return written


def listed(runs: Path, fname: str) -> str | None:
    for line in (Path(runs) / "composites.sha256").read_text().splitlines():
        h, _, n = line.partition("  ")
        if n == fname:
            return h
    return None


def rebuild(design, place, day: dt.date, files: dict, den: Path, store: Path,
            runs: Path = D.RUNS, refs: dict = D.REFERENCES, log=print) -> Path:
    """The frame's store file, rebuilt from the files under den by the build's own functions,
    and kept in store only if its SHA-256 is the one composites.sha256 lists."""
    den, store = Path(den), Path(store)
    fname = f"{place.cube}_{day.isoformat()}.npz"
    want = listed(runs, fname)
    if want is None:
        raise FetchFailed(f"{fname} isn't in composites.sha256")
    target = store / fname
    if target.exists():
        got = B.sha256(target)
        if got != want:
            raise FetchFailed(f"{target} has SHA-256 {got}, not the listed {want}; left as it is")
        log(f"{target}: already in place, SHA-256 as listed")
        return target
    rows, _ = B.references(design, {k: refs[k] for k in ("windows", "block_coverage",
                                                         "label_cells")})
    paths = {}
    for rel in files:
        p = PurePosixPath(rel)
        kind = "label" if "labels" in p.parts else p.parent.name
        paths[(kind, name_date(p.name))] = den / rel
    with rasterio.open(paths[("PF-SR", day)]) as s:
        grid = (s.crs, s.transform)
    days = sorted({day} | {d for b in design.blocks for d in design.block_days(day, b)})
    ring = {}
    for d in days:
        hq, qa = B.read_file(paths[("PF-QA", d)], design, "PF-QA", grid, [1, 2, 3])
        bad = B.code_problems(qa)
        if bad:
            raise B.CheckFailed("R1", [f"{place.cube} {d} PF-QA: {x}" for x in bad])
        hs, sr = B.read_file(paths[("PF-SR", d)], design, "PF-SR", grid, [1, 2, 3, 4])
        for h, kind in ((hq, "PF-QA"), (hs, "PF-SR")):
            if h != files[B.relative(paths[(kind, d)], den)]:
                raise FetchFailed(f"{paths[(kind, d)]}: read bytes other than those recorded")
        ring[d] = (sr, qa, paths[("PF-SR", d)].name, paths[("PF-QA", d)].name)
    index = design.places.index(place)
    lost = {(b, n): 0 for b in range(len(design.blocks)) for n in range(len(design.classes))}
    true = {n: 0 for n in range(len(design.classes))}
    tmp = store.parent / f".{store.name}.frame-{os.getpid()}"
    tmp.mkdir(parents=True)
    try:
        out = B.frame(design, index, day, ring, {(place.cube, day): paths[("label", day)]},
                      grid, rows, tmp, lost, true)
        if out["label_sha256"] != files[B.relative(paths[("label", day)], den)]:
            raise FetchFailed(f"{paths[('label', day)]}: read bytes other than those recorded")
        got = B.sha256(tmp / fname)
        if got != want:
            raise FetchFailed(f"the rebuilt {fname} has SHA-256 {got}, not the listed {want}")
        store.mkdir(parents=True, exist_ok=True)
        os.replace(tmp / fname, target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"{target}: rebuilt, checks R3 to R7 passed, SHA-256 as listed in composites.sha256")
    return target


def run(design=D.DESIGN, den: Path = config.DEN_HOME, store: Path = D.STORE,
        runs: Path = D.RUNS, refs: dict = D.REFERENCES, archives: Path | None = None,
        host: str = fetch_frame.HOST, port: int = 21, listing: bool = False,
        log=print) -> Path | None:
    place, day = the_frame(design, refs)
    log(f"figure 1's frame: {place.name}, {day.isoformat()}")
    files = wanted(design, place, day, runs)
    todo = files if listing else missing(files, den, log)
    if todo:
        written = fetch_all(todo, place.cube, den, archives, host, port, listing, log)
        if listing:
            log(f"{len(todo)} files found")
            return None
        log(f"{len(written)} files written under {den}, each with the recorded SHA-256")
    return rebuild(design, place, day, files, den, store, runs, refs, log)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true", help="say what it would fetch, writing nothing")
    ap.add_argument("--den-home", type=Path, default=config.DEN_HOME)
    ap.add_argument("--store", type=Path, default=D.STORE)
    ap.add_argument("--archives", type=Path, help="a folder holding the record's zip archives")
    ap.add_argument("--host", default=fetch_frame.HOST)
    ap.add_argument("--port", type=int, default=21)
    a = ap.parse_args(argv)
    try:
        run(den=a.den_home, store=a.store, archives=a.archives, host=a.host, port=a.port,
            listing=a.list)
    except (FetchFailed, B.CheckFailed, G.CheckFailed) as e:
        print(f"stopped: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
