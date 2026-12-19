"""CLI, notebooks, kaggle script and the torch-free import contract."""

from __future__ import annotations

import ast
import os
import re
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


def test_cli_refuses_a_results_dir_from_a_different_run(tmp_path, capsys):
    from qprobe.cli import main

    results = str(tmp_path / "results")
    assert main(["--smoke", "--dry-run", "--results-dir", results]) == 0
    capsys.readouterr()
    # full run pointed at a smoke directory: refuse instead of mixing trees
    code = main(["--stage", "prepare", "--dry-run", "--results-dir", results])
    assert code == 2
    assert "Refusing to resume" in capsys.readouterr().err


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


def _read_notebook(name):
    nbformat = pytest.importorskip("nbformat")
    return nbformat.read(str(REPO_ROOT / "notebooks" / f"{name}.ipynb"), as_version=4)


def _parameters_cell(notebook):
    cells = [
        cell
        for cell in notebook.cells
        if cell["cell_type"] == "code"
        and "parameters" in cell.get("metadata", {}).get("tags", [])
    ]
    assert len(cells) == 1, "each notebook needs exactly one tagged parameters cell"
    return cells[0]


def _parameters_assigned_names(notebook) -> dict:
    tree = ast.parse("".join(_parameters_cell(notebook)["source"]))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        values[target.id] = ast.literal_eval(node.value)
                    except ValueError:
                        values[target.id] = None
    return values


def test_first_cell_of_every_notebook_is_the_parameters_cell():
    for name in NOTEBOOK_NAMES:
        notebook = _read_notebook(name)
        first = notebook.cells[0]
        assert "parameters" in first.get("metadata", {}).get("tags", []), name


def test_every_notebook_defines_smoke_and_model_parameters():
    for name in NOTEBOOK_NAMES:
        values = _parameters_assigned_names(_read_notebook(name))
        assert values.get("SMOKE") is False, name
        assert values.get("MODEL") == "", name


def test_every_notebook_has_the_kaggle_setup_and_passes_the_parameters():
    for name in NOTEBOOK_NAMES:
        notebook = _read_notebook(name)
        code = [cell["source"] for cell in notebook.cells if cell["cell_type"] == "code"]
        setup = "".join(code)
        assert 'GITHUB_USER = "aijadugar"' in setup
        assert "--no-deps" in setup
        assert "kaggle_secrets" in setup
        assert '"/kaggle/working/results_smoke" if SMOKE else "/kaggle/working/results"' in setup
        assert len(code) <= 3, "notebooks must stay thin"
        pipeline_cell = next(cell for cell in code if "qprobe.pipeline" in cell)
        assert "smoke=SMOKE" in pipeline_cell
        assert "model=MODEL or None" in pipeline_cell


def _script_papermill_param_names(script: str) -> set[str]:
    names = set()
    for line in script.splitlines():
        if "PAYLOAD+=(-p" in line:
            names.update(re.findall(r"-p\s+([A-Za-z_][A-Za-z0-9_]*)", line))
    return names


def test_kaggle_papermill_params_exist_in_every_parameters_cell():
    """Every `-p NAME` must be a variable defined in the parameters cell."""
    script = (REPO_ROOT / "scripts" / "kaggle_run.sh").read_text(encoding="utf-8")
    names = _script_papermill_param_names(script)
    assert {"SMOKE", "MODEL"} <= names, names
    for notebook_name in NOTEBOOK_NAMES:
        defined = set(_parameters_assigned_names(_read_notebook(notebook_name)))
        assert names <= defined, f"{notebook_name}: undefined {names - defined}"


def test_kaggle_script_uses_done_markers_and_safe_array_expansion():
    script = (REPO_ROOT / "scripts" / "kaggle_run.sh").read_text(encoding="utf-8")
    # A bare non-empty test on the executed notebook is not proof of success.
    assert "[[ -s" not in script
    assert ".done" in script and "DONE_MARKER" in script
    assert "tail -n 40" in script
    # old-bash-safe empty-array expansion under `set -u`
    assert '${PAYLOAD[@]+"${PAYLOAD[@]}"}' in script
    # smoke runs get their own roots
    assert "results_smoke" in script and "executed_smoke" in script
    # editable install falls back to PYTHONPATH without touching torch
    assert "pip install -q --no-deps -e ." in script
    assert 'export PYTHONPATH="${PWD}/src:' in script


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


def test_kaggle_script_reports_mode_from_run_meta():
    script = (REPO_ROOT / "scripts" / "kaggle_run.sh").read_text(encoding="utf-8")
    assert "run_meta.json" in script
    assert "detect_results_mode" in script
    assert 'Mode: SMOKE RUN -- NOT FINAL RESULTS' in script
    assert "paper_assets_smoke" in script
    assert "paper_assets_smoke.zip" in script
    # The final output line is the mode `case` block; its smoke branch must be
    # the dedicated smoke line, and nothing prints REAL RESULTS after it.
    assert script.rstrip().endswith("esac")
    tail = script.rsplit("case ", 1)[-1]
    assert 'smoke) echo "Mode: SMOKE RUN -- NOT FINAL RESULTS"' in tail
    assert 'full|unknown) echo "Mode: REAL RESULTS"' in tail


def test_kaggle_script_defaults_hf_home_on_kaggle():
    script = (REPO_ROOT / "scripts" / "kaggle_run.sh").read_text(encoding="utf-8")
    assert "HF_HOME" in script
    assert "/tmp/hf_cache" in script
    assert "export HF_HOME" in script


def test_kaggle_script_only_builds_paper_assets_with_notebook_07():
    script = (REPO_ROOT / "scripts" / "kaggle_run.sh").read_text(encoding="utf-8")
    assert "includes_paper_notebook()" in script
    assert 'if ! includes_paper_notebook "${FROM_IDX}" "${TO_IDX}"; then' in script
    assert "PAPER_ASSETS_BUILT" in script
    # the assets zip is guarded by the built flag, so partial runs never ship stale assets
    assert '"${PAPER_ASSETS_BUILT}" -eq 1' in script
    assert "print_completed_notebooks" in script


def test_includes_paper_notebook_helper():
    bash = shutil_which("bash")
    if bash is None:
        pytest.skip("bash not available")
    script = (REPO_ROOT / "scripts" / "kaggle_run.sh").read_text(encoding="utf-8")
    function = re.search(
        r"^includes_paper_notebook\(\) \{.*?^\}", script, re.MULTILINE | re.DOTALL
    )
    assert function is not None
    snippet = "LAST_NOTEBOOK_INDEX=7\n" + function.group(0)
    for from_idx, to_idx, expected in (
        (0, 5, "NO"),
        (3, 6, "NO"),
        (0, 7, "YES"),
        (7, 7, "YES"),
        (0, 8, "YES"),
        (8, 9, "NO"),
    ):
        completed = subprocess.run(
            [
                bash,
                "-c",
                snippet
                + f'\nif includes_paper_notebook {from_idx} {to_idx}; then echo YES; else echo NO; fi',
            ],
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == expected, (from_idx, to_idx, completed.stdout)


def _make_kaggle_sandbox(tmp_path):
    """Fake pip/papermill/python so kaggle_run.sh can run without GPU or network."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.log"
    calls.write_text("", encoding="utf-8")
    real_python = Path(sys.executable).as_posix()
    calls_posix = calls.as_posix()

    def write_shim(name: str, body: str) -> None:
        path = bin_dir / name
        path.write_text(body, encoding="utf-8", newline="\n")
        path.chmod(0o755)

    write_shim("pip", "#!/usr/bin/env bash\nexit 0\n")
    write_shim("papermill", "#!/usr/bin/env bash\nexit 0\n")
    write_shim("nvidia-smi", '#!/usr/bin/env bash\necho "GPU 0: fake"\n')
    write_shim(
        "python",
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'if [[ "${1:-}" == "scripts/verify_setup.py" ]]; then',
                f'  echo verify_setup >> "{calls_posix}"',
                "  exit 0",
                "fi",
                'if [[ "${1:-}" == "scripts/make_paper_assets.py" ]]; then',
                f'  echo "make_paper_assets $*" >> "{calls_posix}"',
                "  exit 0",
                "fi",
                f'exec "{real_python}" "$@"',
                "",
            ]
        ),
    )
    return bin_dir, calls


def _run_kaggle_script(tmp_path, *args):
    bash = shutil_which("bash")
    if bash is None:
        pytest.skip("bash not available")
    bin_dir, calls = _make_kaggle_sandbox(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = os.environ.copy()
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["WORKSPACE"] = workspace.as_posix()
    env.pop("HF_HOME", None)
    completed = subprocess.run(
        [bash, str(REPO_ROOT / "scripts" / "kaggle_run.sh"), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout, calls.read_text(encoding="utf-8"), workspace


def test_kaggle_script_partial_run_skips_paper_assets(tmp_path):
    stdout, calls, workspace = _run_kaggle_script(tmp_path, "--from", "0", "--to", "5")

    assert "make_paper_assets" not in calls
    assert "Skipping paper assets" in stdout
    assert "Partial run: paper assets were NOT built" in stdout
    assert "done: 00_kaggle_setup" in stdout
    assert "done: 05_train_probes" in stdout
    assert "done: 06_evaluate_transfer" not in stdout
    # results are still zipped; no paper-asset zip is produced
    assert (workspace / "results.zip").exists()
    assert not (workspace / "paper_assets.zip").exists()
    assert not (workspace / "paper_assets_smoke.zip").exists()
    lines = [line for line in stdout.splitlines() if line.strip()]
    assert lines[-1] == "Mode: PARTIAL RUN -- PAPER ASSETS NOT BUILT"


def test_kaggle_script_full_range_builds_paper_assets(tmp_path):
    stdout, calls, workspace = _run_kaggle_script(tmp_path, "--from", "0", "--to", "7")

    assert "make_paper_assets" in calls
    assert "done: 07_figures_tables_paper" in stdout
    assert "Skipping paper assets" not in stdout
    assert (workspace / "results.zip").exists()
    lines = [line for line in stdout.splitlines() if line.strip()]
    # The shim never creates metrics, so the script takes the clearly-labelled demo path.
    assert lines[-1] == "Mode: SYNTHETIC DEMO -- NOT RESULTS"


def test_verify_setup_exists_and_has_kaggle_flag():
    script = REPO_ROOT / "scripts" / "verify_setup.py"
    text = script.read_text(encoding="utf-8")
    assert "--kaggle" in text
    assert "sys.exit(main())" in text
    assert "QPROBE_MIN_RESULTS_GB" in text
    assert "QPROBE_MIN_HF_CACHE_GB" in text
    assert "/tmp/hf_cache" in text


def test_run_stage_script_points_at_the_cli():
    text = (REPO_ROOT / "scripts" / "run_stage.py").read_text(encoding="utf-8")
    assert "from qprobe.cli import main" in text
    assert "placeholder" not in text.lower()


def shutil_which(name):
    import shutil

    return shutil.which(name)
