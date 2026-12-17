#!/usr/bin/env python
"""Generate the eight thin Kaggle notebooks with ``nbformat``.

The notebooks only contain markdown plus a few cells calling
``qprobe.pipeline`` -- all logic lives in the package so the CLI and the
notebooks share one code path. Every notebook starts with the same Kaggle
setup cell (clone/pull with one ``GITHUB_USER`` variable, ``pip install
--no-deps -e .``, HF_TOKEN from Kaggle secrets, GPU info, results dir).

    python scripts/make_notebooks.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parent.parent / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

GITHUB_USER = "aijadugar"
REPO_NAME = "question-only-probes-multihop"

# Papermill overrides the values in this cell with `-p NAME VALUE`. It must run
# before every cell that uses SMOKE / MODEL, hence it is the first cell.
PARAMETERS_CELL = '''\
# --- papermill parameters (overridden by kaggle_run.sh with -p NAME VALUE) -------
SMOKE = False   # -p SMOKE True  -> 20 questions/dataset, N=3 samples, results_smoke/
MODEL = ""      # -p MODEL <registry key or HF id>  (empty = configs/default.yaml)
'''

SETUP_CELL = f'''\
# --- Kaggle setup (identical in every notebook) ---------------------------------
import os
import subprocess
import sys

GITHUB_USER = "{GITHUB_USER}"
REPO = "{REPO_NAME}"
REPO_DIR = f"/kaggle/working/{{REPO}}"
# A smoke run gets its own results root so it can never mix with a full run.
RESULTS_DIR = "/kaggle/working/results_smoke" if SMOKE else "/kaggle/working/results"

if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", f"https://github.com/{{GITHUB_USER}}/{{REPO}}.git", REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=False)
os.chdir(REPO_DIR)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"], check=False)

try:  # HF_TOKEN is a Kaggle secret; entirely optional
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    from huggingface_hub import login
    login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
    print("HF_TOKEN loaded from Kaggle secrets")
except Exception as exc:
    print(f"No HF_TOKEN (fine for public models): {{type(exc).__name__}}")

import torch  # noqa: E402

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {{i}}: {{torch.cuda.get_device_name(i)}}")
    print("GPU count:", torch.cuda.device_count())
else:
    print("No GPU visible -- CPU fallback")
print("results dir:", RESULTS_DIR)
os.makedirs(RESULTS_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(REPO_DIR, "src"))
# --------------------------------------------------------------------------------
'''

SETTINGS_MD = """\
## Kaggle settings

* Accelerator: **GPU T4 x2**
* Internet: **On**
* Secret: `HF_TOKEN` (only needed for gated models)
"""


def _notebook(cells_source, title, subtitle):
    return {"title": title, "subtitle": subtitle, "cells": cells_source}


NOTEBOOKS = [
    _notebook(
        [
            ("markdown", "# 00 - Kaggle setup\n\n" + SETTINGS_MD),
            ("code", SETUP_CELL),
            (
                "code",
                "from qprobe.models import load_model_registry, select_devices\n"
                "from qprobe.pipeline import build_context, ensure_model\n\n"
                "ctx = build_context(results_dir=RESULTS_DIR, smoke=SMOKE, model=MODEL or None)\n"
                "ensure_model(ctx)\n"
                "print('model:', ctx.model_id)\n"
                "print('devices:', select_devices(ctx.config.device, ctx.config.fallback_device))\n"
                "print('registry:', sorted(load_model_registry()))",
            ),
            (
                "markdown",
                "Sanity checks only. The next notebook prepares the data splits.",
            ),
        ],
        "00_kaggle_setup",
        "Environment, GPU and model sanity checks.",
    ),
    _notebook(
        [
            ("markdown", "# 01 - Prepare data\n\n" + SETTINGS_MD),
            ("code", SETUP_CELL),
            (
                "code",
                "from qprobe.pipeline import build_context, run_stage\n\n"
                "ctx = build_context(results_dir=RESULTS_DIR, smoke=SMOKE, model=MODEL or None)\n"
                "print(run_stage(ctx, 'prepare'))",
            ),
            (
                "markdown",
                "Writes `results/data/<dataset>_{train,val,test}.jsonl` with deterministic,\n"
                "de-duplicated splits and a manifest.",
            ),
        ],
        "01_prepare_data",
        "Load, filter, de-duplicate and split TriviaQA / HotpotQA / 2Wiki / MuSiQue.",
    ),
    _notebook(
        [
            ("markdown", "# 02 - Generate and extract\n\n" + SETTINGS_MD),
            ("code", SETUP_CELL),
            (
                "code",
                "from qprobe.pipeline import build_context, run_stage\n\n"
                "ctx = build_context(results_dir=RESULTS_DIR, smoke=SMOKE, model=MODEL or None)\n"
                "print(run_stage(ctx, 'generate'))",
            ),
            (
                "markdown",
                "Greedy generation for every split, then TBG / SLT feature extraction.\n"
                "TBG is read from the prompt alone; SLT from prompt+answer.",
            ),
        ],
        "02_generate_and_extract",
        "Greedy answers, correctness labels, TBG/SLT hidden states.",
    ),
    _notebook(
        [
            ("markdown", "# 03 - Sampling and semantic entropy\n\n" + SETTINGS_MD),
            ("code", SETUP_CELL),
            (
                "code",
                "from qprobe.pipeline import build_context, run_stage\n\n"
                "ctx = build_context(results_dir=RESULTS_DIR, smoke=SMOKE, model=MODEL or None)\n"
                "print(run_stage(ctx, 'sample'))",
            ),
            (
                "markdown",
                "N=10 samples per test question, then bidirectional-entailment clustering\n"
                "(DeBERTa-MNLI on cuda:1) for semantic entropy and self-consistency.",
            ),
        ],
        "03_sampling_semantic_entropy",
        "N samples, discrete semantic entropy, semantic self-consistency.",
    ),
    _notebook(
        [
            ("markdown", "# 04 - Verbalized confidence and P(True)\n\n" + SETTINGS_MD),
            ("code", SETUP_CELL),
            (
                "code",
                "from qprobe.pipeline import build_context, run_stage\n\n"
                "ctx = build_context(results_dir=RESULTS_DIR, smoke=SMOKE, model=MODEL or None)\n"
                "print(run_stage(ctx, 'verbalized'))",
            ),
        ],
        "04_verbalized_and_ptrue",
        "Self-reported confidence and normalized P(True).",
    ),
    _notebook(
        [
            ("markdown", "# 05 - Train probes\n\n" + SETTINGS_MD),
            ("code", SETUP_CELL),
            (
                "code",
                "from qprobe.pipeline import build_context, run_stage\n\n"
                "ctx = build_context(results_dir=RESULTS_DIR, smoke=SMOKE, model=MODEL or None)\n"
                "print(run_stage(ctx, 'probes'))",
            ),
            (
                "markdown",
                "Layer chosen on validation only; scaler fitted on train only.\n"
                "The TriviaQA probe is the transfer probe used on every target set.",
            ),
        ],
        "05_train_probes",
        "Fit TBG and SLT probes; select layers on validation.",
    ),
    _notebook(
        [
            ("markdown", "# 06 - Evaluate transfer\n\n" + SETTINGS_MD),
            ("code", SETUP_CELL),
            (
                "code",
                "from qprobe.pipeline import build_context, run_stage\n\n"
                "ctx = build_context(results_dir=RESULTS_DIR, smoke=SMOKE, model=MODEL or None)\n"
                "print(run_stage(ctx, 'evaluate'))",
            ),
            (
                "markdown",
                "AUROC + bootstrap CI, AURAC, selective accuracy, ECE/Brier after Platt\n"
                "scaling (fitted on TriviaQA validation), failure counts and measured costs.",
            ),
        ],
        "06_evaluate_transfer",
        "Metrics, calibration and cost tables.",
    ),
    _notebook(
        [
            ("markdown", "# 07 - Figures, tables and paper assets\n\n" + SETTINGS_MD),
            ("code", SETUP_CELL),
            (
                "code",
                "from qprobe.pipeline import build_context, run_stage\n\n"
                "ctx = build_context(results_dir=RESULTS_DIR, smoke=SMOKE, model=MODEL or None)\n"
                "print(run_stage(ctx, 'figures'))\n"
                "print(run_stage(ctx, 'paper'))",
            ),
            (
                "markdown",
                "Figures land in `results/figures/`. Paper assets (formulas, diagrams,\n"
                "tables, values, Overleaf bundle) land in `paper_assets/`.",
            ),
        ],
        "07_figures_tables_paper",
        "Render figures, tables, values and the Overleaf bundle.",
    ),
]


def build_notebook(spec) -> "Any":
    import nbformat as nbf

    notebook = nbf.v4.new_notebook()
    # Every notebook starts with the papermill parameters cell, tagged so
    # `papermill -p SMOKE True` / `-p MODEL <id>` can override it.
    cells = [nbf.v4.new_code_cell(PARAMETERS_CELL, metadata={"tags": ["parameters"]})]
    for index, (kind, source) in enumerate(spec["cells"]):
        if index == 0:
            source = str(source)
        if kind == "markdown":
            cells.append(nbf.v4.new_markdown_cell(source))
        else:
            cells.append(nbf.v4.new_code_cell(source))
    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
        "qprobe": {"title": spec["title"], "subtitle": spec["subtitle"]},
    }
    return notebook


def write_notebooks(out_dir: Path | str) -> list[Path]:
    import nbformat as nbf

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for spec in NOTEBOOKS:
        notebook = build_notebook(spec)
        nbf.validate(notebook)
        path = out / f"{spec['title']}.ipynb"
        nbf.write(notebook, str(path))
        written.append(path)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate the Kaggle notebooks.")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "notebooks"))
    args = parser.parse_args(argv)
    written = write_notebooks(args.out_dir)
    for path in written:
        print(f"wrote {path}")
    print(f"{len(written)} notebooks generated and nbformat-validated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
