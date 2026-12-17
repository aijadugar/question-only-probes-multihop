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
2. `pip install -q --no-deps --no-build-isolation -e .` and
   `pip install -q -r requirements-kaggle.txt` — **torch and transformers are never
   upgraded**, so Kaggle's CUDA builds stay intact.
3. Prints `nvidia-smi` and the detected GPU count, warns when fewer than 2 GPUs are
   visible, reads `HF_TOKEN` if it is exported, and falls back off gated models when
   it is not.
4. Runs `python scripts/verify_setup.py --kaggle` as a preflight and stops on failure.
5. Executes notebooks `00`–`07` in order with papermill, writing the executed copy and
   a log per notebook to `/kaggle/working/results/executed_notebooks/`, and printing
   the elapsed time per notebook. It stops at the first failure and prints the tail of
   that notebook's log.
6. Is resumable: a rerun skips notebooks whose executed copy already exists, and every
   pipeline stage appends to JSONL and resumes from the last saved record.
7. Builds the paper assets (`scripts/make_paper_assets.py`) and zips the results to
   `/kaggle/working/results.zip` and the assets to `/kaggle/working/paper_assets.zip`.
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

* `results.zip` — splits, raw signals, metrics, figures, tables, manifests, logs
* `paper_assets.zip` — formulas, diagrams, figures, tables, values, and a
  `README_UPLOAD.txt` explaining how to place the folder next to `paper/main.tex`
  on Overleaf

## Runtime expectations

The script prints measured throughput, so the projection is never guessed. As a
rough guide on 2xT4:

* smoke run: a few minutes
* full run: the greedy generation and the N=10 sampling dominate; the notebook logs
  print questions/second per stage and `--smoke` prints the projected wall-clock

If a stage is killed, just rerun the same command: completed work is skipped and the
manifest of each finished stage is already on disk.
