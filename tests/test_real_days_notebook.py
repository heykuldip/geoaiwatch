"""The real-days post's notebook and environment file: the rows the notebook's first part shows,
each a number as the post states it; the figures it draws, byte for byte as the render recorded
them where the libraries are the render's; and the versions the environment file pins, those the
build, the runs and the figures recorded. The notebook's cells run in this test as they are,
except its first, which sets up Colab and runs under nbmake."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("IPython")

ROOT = Path(__file__).resolve().parents[1]
POST = ROOT / "posts" / "2026-12-real-days"
RUNS = POST / "runs"
NOTEBOOK = POST / "real_days.ipynb"
MINUS = "\u2212"
RESULTS = pytest.mark.skipif(not (RUNS / "cell_level.csv").exists(), reason="the run's tables")

SHOWN = [
    ("images; at each place; their map dates", "84; 21, 21, 21, 21; 2018-04-01 to 2019-12-01"),
    ("folds; seeds; runs", "4; 3; 12"),
    ("test tiles entirely filled in on their map dates, of 336", "211"),
    ("labeled pixels with no fully-actual day, days 1-30; days 61-90", "3%; 1%"),
    ("figure 1's image", "Renshou, 2019-12-01"),
    ("its pixels with a fully-actual day, days 1-30, 31-60 and 61-90", "24%, 100%, 100%"),
    ("its quarters entirely filled in on the map date", "4 of 4"),
    ("change in mIoU over the baseline, one, two and three months", "+0.006, +0.015, +0.021"),
    ("folds with a gain, each", "4, 4, 4"),
    ("three months, the lowest and the highest fold", "+0.011 to +0.028"),
    ("three months, folds at +0.020 or more", "3 of 4"),
    ("three months, on the tiles with a fully-actual day in every pixel in all three months; "
     "their number", "+0.022; 269"),
    ("three months, each fold's pixels pooled", "+0.018"),
    ("three months, the standard deviation of a fold's three seeds", "0.018, 0.018, 0.001, 0.004"),
    ("three months, the northwest fold's lowest seed", f"{MINUS}0.010"),
    ("three months, runs with a gain, of 12", "11"),
    ("each month added: the most recent, the next, the oldest", "+0.006, +0.009, +0.006"),
    ("folds in which each older month added less than the one before", "0"),
    ("the oldest month in the northwest fold; its seeds below zero", f"{MINUS}0.008; 3 of 3"),
    ("three months, IoU by type: agriculture, water, forest and other vegetation, soil, "
     "impervious", "+0.038, +0.026, +0.019, +0.014, +0.009"),
    ("folds with a gain, each type in the same order", "4, 4, 4, 4, 4"),
    ("agriculture with each fold's pixels pooled; in the northwest fold", f"+0.017; {MINUS}0.035"),
    ("a tile's agriculture mapped as forest and other vegetation, baseline to three months",
     "32% to 30%"),
    ("a tile's forest and other vegetation mapped as agriculture, the same", "12% to 11%"),
    ("folds in which both fell", "4 of 4"),
    ("three months, after 20, 40 and 80 passes", "+0.016, +0.018, +0.024"),
    ("the oldest month added, after 20, 40 and 80 passes", "+0.010, +0.009, +0.014"),
    ("the most recent month added, after 20, 40 and 80 passes", "+0.002, +0.003, +0.005"),
    ("three months, on tiles fully actual on their map dates, entirely filled in, the rest",
     "+0.021, +0.021, +0.023"),
    ("their tiles", "60, 211, 65"),
    ("tiles entirely filled in at Renshou; at Andong, of 84 each", "64; 34"),
]


def cells():
    nb = json.loads(NOTEBOOK.read_text())
    return [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def first_part():
    """The code cells between the headings of parts 1 and 2."""
    out, inside = [], False
    for kind, text in cells():
        if kind == "markdown" and text.startswith("## "):
            inside = text.startswith("## 1.")
        elif kind == "code" and inside:
            out.append(text)
    return out


def namespace():
    scripts = str(POST / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return {"POST": POST, "ROOT": ROOT, "Path": Path}


@RESULTS
def test_the_first_part_shows_the_posts_numbers():
    ns, shown = namespace(), []
    for text in first_part():
        if "display(" in text:
            continue
        exec(compile(text, str(NOTEBOOK), "exec"), ns)
        if text.rstrip().endswith("table(rows)"):
            shown += ns["rows"]
    assert shown == SHOWN


def software_of_render():
    return json.loads((POST / "figures" / "figures.json").read_text())["software"]


@RESULTS
def test_the_figures_are_the_committed_ones_with_the_renders_libraries():
    import matplotlib
    import numpy

    want = software_of_render()
    got = {"python": sys.version.split()[0], "numpy": numpy.__version__,
           "matplotlib": matplotlib.__version__}
    if got != want:
        pytest.skip(f"the render used {want}, this environment {got}")
    ns = namespace()
    for text in first_part():
        exec(compile(text, str(NOTEBOOK), "exec"), ns)
    outputs = json.loads((POST / "figures" / "figures.json").read_text())["outputs"]
    drawn = {n: hashlib.sha256((ns["FIGDIR"] / n).read_bytes()).hexdigest()
             for n in ns["G"].FIGS[1:]}
    assert drawn == {n: outputs[n] for n in drawn}


def test_the_notebook_opens_at_the_release_and_takes_figure_1_off_by_default():
    text = dict.fromkeys(["setup", "frame"], "")
    for kind, source in cells():
        if kind == "code" and "REF = " in source:
            text["setup"] = source
        if kind == "code" and "GET_FRAME = " in source:
            text["frame"] = source
    assert re.search(r'^REF = "2026-12-real-days"', text["setup"], re.M)
    assert re.search(r"^GET_FRAME = False$", text["frame"], re.M)
    nb = json.loads(NOTEBOOK.read_text())
    assert all(c.get("outputs", []) == [] and c.get("execution_count") is None
               for c in nb["cells"] if c["cell_type"] == "code")


def test_in_colab_the_notebook_uses_only_a_clean_checkout_of_its_release():
    setup = next(source for kind, source in cells() if kind == "code" and "REF = " in source)
    colab = setup.split('if "google.colab" in sys.modules:')[1].split("\nhere = ")[0]
    assert 'Path(f"/content/geoaiwatch-{REF}")' in colab
    assert 'git("rev-parse", f"{REF}^{{commit}}")' in colab and "raise SystemExit" in colab
    assert '"--porcelain", "--untracked-files=no"' in colab
    assert colab.count("check=True") == 2 and "!git" not in colab and "%cd" not in colab
    assert colab.index("raise SystemExit") < colab.index("os.chdir(repo)")


@RESULTS
def test_the_environment_file_pins_the_versions_the_build_runs_and_figures_used():
    text = (POST / "environment.yml").read_text()
    assert re.search(r"^name: geoaiwatch-real-days$", text, re.M)
    conda = dict(re.findall(r"^  - ([a-z]+)=([0-9.]+)$", text, re.M))
    pip = dict(re.findall(r"^      - ([a-z-]+)==([0-9.]+)$", text, re.M))
    build = json.loads((RUNS / "composite_audit.json").read_text())["software"]
    figures = software_of_render()
    runs = [json.loads(p.read_text())["software"] for p in sorted(RUNS.glob("*_s[0-2].json"))]
    assert len(runs) == 12 and all(r == runs[0] for r in runs)
    run = runs[0]
    assert all(s["python"].startswith(conda["python"] + ".") for s in (build, run, figures))
    assert conda == {"python": conda["python"], "numpy": build["numpy"],
                     "rasterio": build["rasterio"], "matplotlib": figures["matplotlib"]}
    assert all(run[k] == build[k] for k in ("python", "numpy", "rasterio", "gdal"))
    assert figures["numpy"] == build["numpy"]
    torch, cuda = run["torch"].split("+cu")
    assert pip == {"torch": torch, "torchvision": "0.19.1",
                   "segmentation-models-pytorch": run["smp"]}
    assert f"https://download.pytorch.org/whl/cu{cuda}\n" in text
    assert run["cuda"].replace(".", "") == cuda
