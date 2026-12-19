# Running on Kaggle

## Notebook settings (exact)

| Setting | Value |
|---|---|
| Accelerator | **GPU T4 x2** |
| Internet | **On** |
| Persistence | *Files only* (or *Files and variables*, either works) |
| Secret | `HF_TOKEN` (optional — only needed for gated models such as Llama-3.2) |

`HF_TOKEN` is read through `kaggle_secrets.UserSecretsClient().get_secret("HF_TOKEN")`;
if the secret is absent the setup cell prints a message and continues, because the
default model (`Qwen/Qwen2.5-3B-Instruct`) and the NLI model
(`microsoft/deberta-large-mnli`) are both public. Gated models are skipped cleanly.

## One cell to paste

In a fresh Kaggle notebook with the settings above, paste this into a single cell:

```bash
!git clone https://github.com/aijadugar/question-only-probes-multihop && cd question-only-probes-multihop && bash scripts/kaggle_run.sh --smoke
```

For the full run (everything the paper needs) drop `--smoke`:

```bash
!git clone https://github.com/aijadugar/question-only-probes-multihop && cd question-only-probes-multihop && bash scripts/kaggle_run.sh
```

If the repository is already cloned, run the script from inside it — it detects the
checkout and will `git pull` instead of cloning:

```bash
!cd /kaggle/working/question-only-probes-multihop && bash scripts/kaggle_run.sh
```

## What the script does

1. Finds the repo folder, otherwise clones (or `git pull`s) it into `/kaggle/working`.
2. Tries `pip install -q --no-deps -e .`; if the preinstalled setuptools refuses it,
   falls back to `export PYTHONPATH="$PWD/src:$PYTHONPATH"` with a warning. Then
   `pip install -q -r requirements-kaggle.txt` — **torch and transformers are never
   upgraded**, so Kaggle's CUDA builds stay intact.
3. Prints `nvidia-smi` and the detected GPU count, warns when fewer than 2 GPUs are
   visible, reads `HF_TOKEN` if it is exported, and falls back off gated models when
   it is not.
4. Runs `python scripts/verify_setup.py --kaggle` as a preflight and stops on failure.
5. Executes notebooks `00`–`07` in order with papermill, passing the run mode with
   `-p SMOKE True|False` (and `-p MODEL <id>` when `--model` is set). A smoke run
   writes to `/kaggle/working/results_smoke/` and `/kaggle/working/executed_smoke/`;
   a full run uses `/kaggle/working/results/` (executed copies under
   `results/executed_notebooks/`). It stops at the first failure and prints the last
   40 lines of that notebook's log.
6. Is resumable: a rerun skips a notebook only when its `<name>.done` marker exists
   (written after papermill exits 0), and every pipeline stage appends to JSONL and
   resumes from the last saved record. `results/run_meta.json` records the mode,
   sample count and model; the pipeline refuses to resume a directory produced by a
   different run.
7. Reads `mode` from `<results>/run_meta.json`, builds the paper assets
   (`scripts/make_paper_assets.py --results-dir <results>`) and zips the results to
   `/kaggle/working/results.zip` (`results_smoke.zip` for a smoke run) and the assets
   to `/kaggle/working/paper_assets.zip` (`paper_assets_smoke.zip` for smoke; the
   smoke assets live in `paper_assets_smoke/`, are watermarked, set `\SmokeMode{1}`
   and never touch `README.md`). The script's final line reports the mode; a smoke
   run ends with `Mode: SMOKE RUN -- NOT FINAL RESULTS`, never `REAL RESULTS`.
   A `trap` guarantees the zips are written even when a step fails.

## Options

```text
bash scripts/kaggle_run.sh [--smoke] [--model qwen25_3b] [--from N] [--to M]
                           [--include-features] [--no-zip]
```

| Flag | Effect |
|---|---|
| `--smoke` | 20 questions per dataset, N=3 samples; prints accuracy per dataset, questions/second per stage and the projected full-run time. |
| `--model NAME` | Registry key from `configs/models.yaml` (`qwen25_3b`, `phi3_5_mini`, `llama32_3b`) or a full Hugging Face id. |
| `--from N` / `--to M` | Run only notebooks N..M (0-based, inclusive). |
| `--include-features` | Also zip the `features/` shards (`.npy`); off by default because they are large. |
| `--no-zip` | Skip packaging at the end. |

## Where to download the results

The Kaggle **Output** panel (right-hand sidebar) exposes everything written under
`/kaggle/working`:

* `results.zip` (`results_smoke.zip` for a smoke run) — splits, raw signals, metrics,
  figures, tables, manifests, logs
* `paper_assets.zip` (`paper_assets_smoke.zip` for a smoke run) — one self-contained
  Overleaf bundle: `main.tex`, `references.bib`, `formulas.tex`, `values.tex`,
  `figures/`, `diagrams/`, `tables/` and a `README_UPLOAD.txt`. Upload the folder
  (or the zip) and compile `main.tex`.

## Disk and cache

`scripts/verify_setup.py` checks the results disk and the Hugging Face cache disk
separately. Override the thresholds (in GB, default 20) with
`QPROBE_MIN_RESULTS_GB` and `QPROBE_MIN_HF_CACHE_GB`. On Kaggle `HF_HOME`
defaults to `/tmp/hf_cache` unless it is already set.

## Runtime expectations

The script prints measured throughput, so the projection is never guessed. As a
rough guide on 2xT4:

* smoke run: a few minutes
* full run: the greedy generation and the N=10 sampling dominate; the notebook logs
  print questions/second per stage and `--smoke` prints the projected wall-clock

If a stage is killed, just rerun the same command: completed work is skipped and the
manifest of each finished stage is already on disk.
