#!/usr/bin/env bash
# Single command for a Kaggle notebook (Accelerator: GPU T4 x2, Internet: On).
#
#   bash scripts/kaggle_run.sh [--smoke] [--model qwen25_3b] [--from N] [--to M]
#                              [--include-features] [--no-zip]
#
# Clones/pulls the repo, installs the package without touching Kaggle's
# torch/transformers, runs the preflight, executes notebooks 00-07 with
# papermill (stopping at the first failure), then zips the results and the
# paper assets. A failure trap still zips whatever completed.
set -euo pipefail

# Kaggle's working disk is small; keep the Hugging Face cache on /tmp unless
# the caller already chose a location.
if [[ -z "${HF_HOME:-}" ]] && { [[ -d /kaggle ]] || [[ -n "${KAGGLE_KERNEL_RUN_TYPE:-}" ]]; }; then
  export HF_HOME="/tmp/hf_cache"
fi

GITHUB_USER="${GITHUB_USER:-aijadugar}"
REPO="${REPO:-question-only-probes-multihop}"
WORKSPACE="${WORKSPACE:-/kaggle/working}"
REPO_DIR="${WORKSPACE}/${REPO}"

LAST_NOTEBOOK_INDEX=7  # 07_figures_tables_paper builds the paper assets
SMOKE=0
MODEL=""
FROM_IDX=0
TO_IDX="${LAST_NOTEBOOK_INDEX}"
INCLUDE_FEATURES=0
NO_ZIP=0

usage() {
  grep '^#' "$0" | sed 's/^# \{0,1\}//' | head -n 12
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --model) MODEL="${2:?--model needs a value}"; shift 2 ;;
    --from) FROM_IDX="${2:?--from needs a value}"; shift 2 ;;
    --to) TO_IDX="${2:?--to needs a value}"; shift 2 ;;
    --include-features) INCLUDE_FEATURES=1; shift ;;
    --no-zip) NO_ZIP=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ ! "${FROM_IDX}" =~ ^[0-9]+$ || ! "${TO_IDX}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: --from/--to must be integers" >&2
  exit 2
fi

# A smoke run and a full run never share a tree: separate results root,
# separate executed-notebook root, separate zip.
if [[ "${SMOKE}" -eq 1 ]]; then
  RESULTS_DIR="${WORKSPACE}/results_smoke"
  EXEC_DIR="${WORKSPACE}/executed_smoke"
  RESULTS_ZIP="${WORKSPACE}/results_smoke.zip"
  MODE_LABEL="smoke"
else
  RESULTS_DIR="${WORKSPACE}/results"
  EXEC_DIR="${RESULTS_DIR}/executed_notebooks"
  RESULTS_ZIP="${WORKSPACE}/results.zip"
  MODE_LABEL="full"
fi

# Defaults; the paper-asset location is refined from run_meta.json after the
# notebooks run (see section 6). Never guessed from the --smoke flag.
RESULTS_MODE="unknown"
PAPER_ASSET_MODE="unknown"
PAPER_ASSETS_BUILT=0
ASSETS_DIR="${REPO_DIR}/paper_assets"
ASSETS_ZIP="${WORKSPACE}/paper_assets.zip"

log() { printf '\n=== %s ===\n' "$*"; }

# True when the requested notebook range includes the final notebook (07),
# the only one that builds paper assets.
includes_paper_notebook() {
  local from="$1"
  local to="$2"
  (( from <= LAST_NOTEBOOK_INDEX && to >= LAST_NOTEBOOK_INDEX ))
}

# Print which notebook stages completed (done markers are the source of truth).
print_completed_notebooks() {
  echo "Completed notebook stages in ${EXEC_DIR}:"
  local found=0
  for name in "${NOTEBOOKS[@]}"; do
    if [[ -f "${EXEC_DIR}/${name}.done" ]]; then
      echo "  done: ${name}"
      found=1
    fi
  done
  if [[ "${found}" -eq 0 ]]; then
    echo "  (none)"
  fi
}

# Read `mode` from <results>/run_meta.json; prints smoke|full|unknown.
detect_results_mode() {
  python - "$1" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "run_meta.json"
try:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mode = payload.get("mode")
except Exception:
    mode = None
print(mode if mode in ("smoke", "full") else "unknown")
PY
}

# ---------------------------------------------------------------------------
# 1. Locate or clone the repository
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/../pyproject.toml" ]]; then
  REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
  log "Using existing checkout: ${REPO_DIR}"
else
  if [[ -d "${REPO_DIR}/.git" ]]; then
    log "Updating ${REPO_DIR}"
    git -C "${REPO_DIR}" pull --ff-only || echo "WARNING: git pull failed; using the existing checkout"
  else
    log "Cloning https://github.com/${GITHUB_USER}/${REPO}.git"
    git clone "https://github.com/${GITHUB_USER}/${REPO}.git" "${REPO_DIR}"
  fi
fi
cd "${REPO_DIR}"

# ---------------------------------------------------------------------------
# 2. Install without upgrading torch / transformers
# ---------------------------------------------------------------------------
log "Installing package (--no-deps) and Kaggle extras"
# Editable install first; if the preinstalled setuptools refuses it, fall back
# to PYTHONPATH. Neither branch may touch Kaggle's torch / transformers.
if pip install -q --no-deps -e .; then
  echo "qprobe installed in editable mode"
else
  echo "WARNING: editable install failed; falling back to PYTHONPATH=${PWD}/src" >&2
  export PYTHONPATH="${PWD}/src:${PYTHONPATH:-}"
fi
pip install -q -r requirements-kaggle.txt
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"

# ---------------------------------------------------------------------------
# 3. GPUs, HF token, gated models
# ---------------------------------------------------------------------------
log "GPU inventory"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "WARNING: nvidia-smi not found"
fi
GPU_COUNT="$(python - <<'PY'
try:
    import torch
    print(torch.cuda.device_count() if torch.cuda.is_available() else 0)
except Exception:
    print(0)
PY
)"
echo "Detected GPU count: ${GPU_COUNT}"
if [[ "${GPU_COUNT}" -lt 2 ]]; then
  echo "WARNING: fewer than 2 GPUs; the NLI model will share cuda:0 (or run on CPU)."
fi

if [[ -n "${HF_TOKEN:-}" ]]; then
  log "HF_TOKEN is set; gated models are permitted"
else
  log "HF_TOKEN is not set; gated models will be skipped"
  if [[ "${MODEL}" == "llama32_3b" || "${MODEL}" == *"Llama-3"* ]]; then
    echo "WARNING: ${MODEL} is gated and HF_TOKEN is unset; falling back to the default model."
    MODEL=""
  fi
fi

# ---------------------------------------------------------------------------
# 4. Preflight
# ---------------------------------------------------------------------------
log "Preflight: scripts/verify_setup.py --kaggle"
if ! python scripts/verify_setup.py --kaggle; then
  echo "ERROR: preflight failed; fix the issues above before running the pipeline." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 5. Papermill execution of notebooks 00..07
# ---------------------------------------------------------------------------
mkdir -p "${RESULTS_DIR}" "${EXEC_DIR}" "${WORKSPACE}"

NOTEBOOKS=(
  00_kaggle_setup
  01_prepare_data
  02_generate_and_extract
  03_sampling_semantic_entropy
  04_verbalized_and_ptrue
  05_train_probes
  06_evaluate_transfer
  07_figures_tables_paper
)

# papermill only understands `-p NAME VALUE`; the names must exist in each
# notebook's tagged "parameters" cell (asserted by tests/test_scripts_and_cli.py).
PAYLOAD=()
if [[ "${SMOKE}" -eq 1 ]]; then
  PAYLOAD+=(-p SMOKE True)
else
  PAYLOAD+=(-p SMOKE False)
fi
if [[ -n "${MODEL}" ]]; then
  PAYLOAD+=(-p MODEL "${MODEL}")
fi

finalize() {
  local exit_code=$?
  if [[ "${NO_ZIP}" -eq 1 || "${ZIPPED:-0}" -eq 1 ]]; then
    return "${exit_code}"
  fi
  log "Packaging results (exit code ${exit_code})"
  ZIPPED=1
  python - "${RESULTS_DIR}" "${RESULTS_ZIP}" "${INCLUDE_FEATURES}" <<'PY' || true
import sys, zipfile
from pathlib import Path
results, target, include_features = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "1"
if not results.exists():
    print("no results directory; nothing to zip")
    raise SystemExit(0)
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(results.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(results)
        if not include_features and (path.suffix in {".npy", ".npz"} or "features" in rel.parts):
            continue
        archive.write(path, str(rel))
print(f"wrote {target} ({target.stat().st_size / 1024**2:.1f} MB)")
PY
  if [[ "${PAPER_ASSETS_BUILT}" -eq 1 && -d "${ASSETS_DIR}" ]]; then
    python - "${ASSETS_DIR}" "${ASSETS_ZIP}" <<'PY' || true
import sys, zipfile
from pathlib import Path
source, target = Path(sys.argv[1]), Path(sys.argv[2])
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(source.rglob("*")):
        if path.is_file():
            archive.write(path, str(source.name / path.relative_to(source)))
print(f"wrote {target} ({target.stat().st_size / 1024**2:.1f} MB)")
PY
  fi
  return "${exit_code}"
}
trap finalize EXIT

for INDEX in "${!NOTEBOOKS[@]}"; do
  NAME="${NOTEBOOKS[${INDEX}]}"
  if (( INDEX < FROM_IDX || INDEX > TO_IDX )); then
    continue
  fi
  INPUT="${REPO_DIR}/notebooks/${NAME}.ipynb"
  OUTPUT="${EXEC_DIR}/${NAME}.executed.ipynb"
  LOGFILE="${EXEC_DIR}/${NAME}.log"
  DONE_MARKER="${EXEC_DIR}/${NAME}.done"

  if [[ ! -f "${INPUT}" ]]; then
    echo "ERROR: missing notebook ${INPUT}" >&2
    exit 1
  fi
  # Only a marker written after papermill exited 0 proves the notebook finished.
  # An executed file alone may be a half-written copy from an interrupted run.
  if [[ -f "${DONE_MARKER}" ]]; then
    echo "Skipping ${NAME}: ${DONE_MARKER} exists (resume)"
    continue
  fi

  log "Running ${NAME} (${MODE_LABEL} mode)"
  START=$(date +%s)
  # ${PAYLOAD[@]+"${PAYLOAD[@]}"} keeps `set -u` happy on old bash when empty.
  if ! papermill "${INPUT}" "${OUTPUT}" ${PAYLOAD[@]+"${PAYLOAD[@]}"} --log-output --no-progress-bar >"${LOGFILE}" 2>&1; then
    echo "ERROR: notebook ${NAME} failed. Last 40 log lines (${LOGFILE}):" >&2
    tail -n 40 "${LOGFILE}" >&2 || true
    exit 1
  fi
  END=$(date +%s)
  : >"${DONE_MARKER}"
  echo "Finished ${NAME} in $((END - START))s"
done

log "Completed notebook stages"
print_completed_notebooks

# ---------------------------------------------------------------------------
# 6. Paper assets (only when notebook 07 is part of the requested range)
# ---------------------------------------------------------------------------
if ! includes_paper_notebook "${FROM_IDX}" "${TO_IDX}"; then
  PAPER_ASSET_MODE="partial"
  log "Skipping paper assets: notebook 07 is outside --from ${FROM_IDX} --to ${TO_IDX}"
  echo "Partial run: paper assets were NOT built; results will still be zipped."
else
  log "Building paper assets"
  # Mode is read from the results' run_meta.json, never from the --smoke flag.
  RESULTS_MODE="$(detect_results_mode "${RESULTS_DIR}")"
  echo "Detected results mode: ${RESULTS_MODE}"
  if [[ "${RESULTS_MODE}" == "smoke" ]]; then
    ASSETS_DIR="${REPO_DIR}/paper_assets_smoke"
    ASSETS_ZIP="${WORKSPACE}/paper_assets_smoke.zip"
  else
    ASSETS_DIR="${REPO_DIR}/paper_assets"
    ASSETS_ZIP="${WORKSPACE}/paper_assets.zip"
  fi

  if [[ -f "${RESULTS_DIR}/metrics/triviaqa.json" ]]; then
    PAPER_ASSET_MODE="${RESULTS_MODE}"
    if python scripts/make_paper_assets.py --results-dir "${RESULTS_DIR}"; then
      PAPER_ASSETS_BUILT=1
    else
      echo "WARNING: paper asset build failed; results are still zipped"
    fi
  else
    PAPER_ASSET_MODE="demo"
    echo "No metrics yet; building clearly-labelled demo assets instead"
    if python scripts/make_paper_assets.py --demo; then
      PAPER_ASSETS_BUILT=1
    else
      echo "WARNING: demo asset build failed"
    fi
  fi
fi

# ---------------------------------------------------------------------------
# 7. Where to download
# ---------------------------------------------------------------------------
log "Done"
echo "Download from the Kaggle output panel:"
echo "  ${RESULTS_ZIP}"
if [[ "${PAPER_ASSETS_BUILT}" -eq 1 ]]; then
  echo "  ${ASSETS_ZIP}"
else
  echo "  (paper assets were not built in this run)"
fi
trap - EXIT
finalize
echo "zips written."
case "${PAPER_ASSET_MODE}" in
  smoke) echo "Mode: SMOKE RUN -- NOT FINAL RESULTS" ;;
  demo) echo "Mode: SYNTHETIC DEMO -- NOT RESULTS" ;;
  partial) echo "Mode: PARTIAL RUN -- PAPER ASSETS NOT BUILT" ;;
  full|unknown) echo "Mode: REAL RESULTS" ;;
  *) echo "Mode: SYNTHETIC DEMO -- NOT RESULTS" ;;
esac