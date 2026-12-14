"""The pixels-or-colors post's notebook and environment file: the rows the notebook shows, each a
number as the post states it; the figures it draws, byte for byte as the render recorded them
where the libraries are the render's; and the versions the environment file pins, those the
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
POST = ROOT / "posts" / "2026-12-pixels-or-colors"
RUNS = POST / "runs"
NOTEBOOK = POST / "pixels_or_colors.ipynb"
MINUS = "−"
RESULTS = pytest.mark.skipif(not (RUNS / "cell_level.csv").exists(), reason="the run's tables")

# each value as the post gives it (draft 4)
SHOWN = [
    ("the sharp image with no Sentinel-2 bands, mIoU", "0.463"),
    ("labeled test pixels whose 30 days held a view classified as clear", "93%"),
    ("images; at each place; their map dates", "96; 24, 24, 24, 24; 2018-01-01 to 2019-12-01"),
    ("folds; seeds; runs", "4; 3; 12"),
    ("figure 1's quarter: pixels whose 30 days held a view classified as clear", "99%"),
    ("3 m pixels beside the four bands; the six bands at 10 m; "
     "the blurred image with ten bands against the sharp one with four", "+0.008; +0.013; +0.005"),
    ("the last: folds positive; its lowest and highest fold", "4; +0.001 to +0.009"),
    ("the last divided by +0.020", "0.25"),
    ("the last after 20 passes", f"{MINUS}0.001"),
    ("the last with each fold's pixels pooled; folds positive", "+0.005; 2"),
    ("the last on the tiles whose every pixel had a view classified as clear in the 30 days; "
     "their number", "+0.004; 156"),
    ("the sharp image against the blurred one, without Sentinel-2; folds positive", "+0.014; 4"),
    ("the six extra bands at 3 m and at 10 m; folds positive, each", "+0.012, +0.013; 4, 4"),
    ("Sentinel-2's four bands at 3 m and at 10 m; folds positive, each", "+0.011, +0.017; 3, 4"),
    ("the six bands at 3 m less at 10 m; folds positive and negative", f"{MINUS}0.001; 2 and 2"),
    ("the sharp image against the blurred one: impervious; agriculture", "+0.033; +0.018"),
    ("each place's impervious pixels in the boundary band, lowest to highest", "79% to 93%"),
    ("the six bands, agriculture, at 3 m and at 10 m", "+0.025, +0.035"),
    ("Sentinel-2's four bands, water, at 3 m and at 10 m", "+0.037, +0.035"),
    ("the trade's share mapped correctly, boundary pixels; other pixels",
     f"{MINUS}0.002; +0.010"),
    ("the trade, impervious", f"{MINUS}0.011"),
    ("the six bands at 10 m after 20, 40, 80 and 120 passes", "+0.013, +0.011, +0.011, +0.013"),
    ("3 m pixels beside the four bands, the same", "+0.014, +0.007, +0.009, +0.008"),
    ("the trade, the same; folds positive, each",
     f"{MINUS}0.001, +0.004, +0.002, +0.005; 3, 3, 3, 4"),
    ("expectations met, of 4", "4"),
    ("folds holding: EX1's three parts; EX2; EX3's four parts; EX4", "4, 2, 3; 4; 4, 4, 4, 3; 2"),
    ("parts reaching +0.020", "0"),
    ("folds whose halves each hold whole places", "NW, NE"),
    ("Fengcheng, the sharp image against the blurred one; its quarters in the less varied half",
     "+0.0205; 96 of 96"),
    ("images with a view classified as clear at every pixel within 90 days", "69"),
    ("the apparent displacement north: each place's median, lowest to highest; "
     "the largest single image", "1.4 to 7.25 m; 9.5 m"),
]


def cells():
    nb = json.loads(NOTEBOOK.read_text())
    return [(c["cell_type"], "".join(c["source"])) for c in nb["cells"]]


def code_after_setup():
    """Every code cell but the first, which sets up Colab."""
    code = [text for kind, text in cells() if kind == "code"]
    assert "REF = " in code[0]
    return code[1:]


def namespace():
    for p in (str(ROOT / "src"), str(POST / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return {"POST": POST, "ROOT": ROOT, "Path": Path}


@RESULTS
def test_the_notebook_shows_the_posts_numbers():
    ns, shown = namespace(), []
    for text in code_after_setup():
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
    for text in code_after_setup():
        if "display(" not in text:
            exec(compile(text, str(NOTEBOOK), "exec"), ns)
    outputs = json.loads((POST / "figures" / "figures.json").read_text())["outputs"]
    drawn = {n: hashlib.sha256((ns["FIGDIR"] / n).read_bytes()).hexdigest()
             for n in ns["G"].FIGS[1:]}
    assert len(drawn) == 3 and drawn == {n: outputs[n] for n in drawn}


def test_the_notebook_opens_at_the_release_with_no_stored_outputs():
    setup = next(text for kind, text in cells() if kind == "code")
    assert re.search(r'^REF = "2026-12-pixels-or-colors"', setup, re.M)
    nb = json.loads(NOTEBOOK.read_text())
    assert all(c.get("outputs", []) == [] and c.get("execution_count") is None
               for c in nb["cells"] if c["cell_type"] == "code")


def test_in_colab_the_notebook_uses_only_a_clean_checkout_of_its_release():
    setup = next(text for kind, text in cells() if kind == "code")
    colab = setup.split('if "google.colab" in sys.modules:')[1].split("\nhere = ")[0]
    assert 'Path(f"/content/geoaiwatch-{REF}")' in colab
    assert 'git("rev-parse", f"{REF}^{{commit}}")' in colab and "raise SystemExit" in colab
    assert '"--porcelain", "--untracked-files=no"' in colab
    assert colab.count("check=True") == 2 and "!git" not in colab and "%cd" not in colab
    assert colab.index("raise SystemExit") < colab.index("os.chdir(repo)")


@RESULTS
def test_the_environment_file_pins_the_versions_the_build_runs_and_figures_used():
    records = sorted(RUNS.glob("*_s[0-2].json"))
    if not records:
        pytest.skip("the run records aren't in this copy")
    text = (POST / "environment.yml").read_text()
    assert re.search(r"^name: geoaiwatch-pixels-or-colors$", text, re.M)
    conda = dict(re.findall(r"^  - ([a-z0-9-]+)=([0-9.]+)$", text, re.M))
    pip = dict(re.findall(r"^      - ([a-z-]+)==([0-9.]+)$", text, re.M))
    build = json.loads((RUNS / "build_audit.json").read_text())["software"]
    figures = software_of_render()
    runs = [json.loads(p.read_text())["software"] for p in records]
    assert len(runs) == 12 and all(r == runs[0] for r in runs)
    run = runs[0]
    assert all(s["python"].startswith(conda["python"] + ".") for s in (build, run, figures))
    assert conda == {"python": conda["python"], "numpy": build["numpy"],
                     "rasterio": build["rasterio"], "libgdal-jp2openjpeg": build["gdal"],
                     "matplotlib": figures["matplotlib"]}
    assert all(run[k] == build[k] for k in ("python", "numpy", "rasterio", "gdal"))
    assert figures["numpy"] == build["numpy"]
    torch, cuda = run["torch"].split("+cu")
    assert pip == {"torch": torch, "torchvision": "0.19.1",
                   "segmentation-models-pytorch": run["smp"]}
    assert f"https://download.pytorch.org/whl/cu{cuda}\n" in text
    assert run["cuda"].replace(".", "") == cuda
