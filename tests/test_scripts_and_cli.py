"""CLI, notebooks, kaggle script and the torch-free import contract."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_NAMES = [
    "00_kaggle_setup",
    "01_prepare_data",
    "02_generate_and_extract",
    "03_sampling_semantic_entropy",
    "04_verbalized_and_ptrue",
    "05_train_probes",
    "06_evaluate_transfer",
    "07_figures_tables_paper",
]


# --------------------------------------------------------------------------- #
# Torch-free import contract
# --------------------------------------------------------------------------- #


TORCH_FREE_PROBE = r"""
import importlib.abc, sys

class Blocker(importlib.abc.MetaPathFinder):
    HEAVY = {"torch", "transformers", "datasets", "sklearn", "scipy", "matplotlib", "pandas"}
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.HEAVY:
            raise ImportError("blocked heavy import: " + name)
        return None

sys.meta_path.insert(0, Blocker())
import qprobe
import qprobe.config
import qprobe.utils
import qprobe.metrics
import qprobe.prompts
import qprobe.data.labels
import qprobe.data.splits
cfg = qprobe.config.load_config("configs/default.yaml")
assert cfg.hash()
print("ok", qprobe.__version__, cfg.datasets.triviaqa.train_size)
"""


def test_light_modules_import_without_heavy_dependencies(tmp_path):
    """A clean interpreter with torch/transformers/datasets blocked must import qprobe."""
    result = subprocess.run(
        [sys.executable, "-c", TORCH_FREE_PROBE],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("ok ")


def test_qprobe_raises_for_unknown_attributes():
    import qprobe

    with pytest.raises(AttributeError):
        _ = qprobe.definitely_not_a_module


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_smoke_dry_run_exercises_every_stage(tmp_path, capsys):
    from qprobe.cli import main

    code = main(
        [
            "--smoke",
            "--dry-run",
            "--results-dir",
            str(tmp_path / "results"),
            "--datasets",
            "triviaqa",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Dry run complete" in out
    for stage in (
        "prepare",
        "generate",
        "sample",
        "verbalized",
        "probes",
        "evaluate",
        "figures",
        "paper",
    ):
        assert stage in out
    assert (tmp_path / "results" / "manifests").is_dir()


def test_cli_requires_a_stage_or_smoke(capsys):
    from qprobe.cli import main

    code = main([])
    assert code == 2
    assert "Nothing to do" in capsys.readouterr().out


def test_cli_rejects_unknown_dataset():
    from qprobe.cli import main

    with pytest.raises(SystemExit):
        main(["--smoke", "--dry-run", "--datasets", "nope"])


def test_parser_defaults():
    from qprobe.cli import build_parser

    args = build_parser().parse_args(["--stage", "prepare"])
    assert args.resume is True
    assert args.smoke is False
    args = build_parser().parse_args(["--stage", "prepare", "--no-resume"])
    assert args.resume is False


# --------------------------------------------------------------------------- #
# Notebooks
# --------------------------------------------------------------------------- #


def test_all_eight_notebooks_exist_and_validate():
    nbformat = pytest.importorskip("nbformat")
    notebook_dir = REPO_ROOT / "notebooks"
    for name in NOTEBOOK_NAMES:
        path = notebook_dir / f"{name}.ipynb"
        assert path.exists(), f"missing {path}"
        nbformat.validate(nbformat.read(str(path), as_version=4))


def test_first_cell_of_every_notebook_is_the_kaggle_setup():
    nbformat = pytest.importorskip("nbformat")
    for name in NOTEBOOK_NAMES:
        notebook = nbformat.read(str(REPO_ROOT / "notebooks" / f"{name}.ipynb"), as_version=4)
        setup = "".join(cell["source"] for cell in notebook.cells if cell["cell_type"] == "code")
        assert 'GITHUB_USER = "aijadugar"' in setup
        assert "--no-deps" in setup
        assert "kaggle_secrets" in setup
        assert "/kaggle/working/results" in setup
        code_cells = [cell for cell in notebook.cells if cell["cell_type"] == "code"]
        assert len(code_cells) <= 3, "notebooks must stay thin"
        assert any("qprobe.pipeline" in cell["source"] for cell in code_cells)


# --------------------------------------------------------------------------- #
# Scripts
# --------------------------------------------------------------------------- #


def test_kaggle_script_parses():
    script = REPO_ROOT / "scripts" / "kaggle_run.sh"
    assert script.exists()
    bash = shutil_which("bash")
    if bash is None:
        pytest.skip("bash not available")
    result = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_kaggle_script_never_upgrades_torch():
    script = (REPO_ROOT / "scripts" / "kaggle_run.sh").read_text(encoding="utf-8")
    installs = [
        line for line in script.splitlines()
        if "pip install" in line and "--no-deps" not in line and "requirements-kaggle" not in line
    ]
    assert installs == [], f"unexpected unpinned installs: {installs}"
    pinned = [
        line.strip()
        for line in (REPO_ROOT / "requirements-kaggle.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert all("torch" not in line and "transformers" not in line for line in pinned), pinned


def test_verify_setup_exists_and_has_kaggle_flag():
    script = REPO_ROOT / "scripts" / "verify_setup.py"
    text = script.read_text(encoding="utf-8")
    assert "--kaggle" in text
    assert "sys.exit(main())" in text


def test_run_stage_script_points_at_the_cli():
    text = (REPO_ROOT / "scripts" / "run_stage.py").read_text(encoding="utf-8")
    assert "from qprobe.cli import main" in text
    assert "placeholder" not in text.lower()


def shutil_which(name):
    import shutil

    return shutil.which(name)
