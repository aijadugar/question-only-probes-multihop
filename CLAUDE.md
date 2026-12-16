# QProbe Conventions

## Package Layout
- `src/qprobe/` - main Python package
  - `config.py` - config loading/merging/hash
  - `utils.py` - seeding, jsonl I/O, resume, manifest
  - `data/` - dataset loaders, schema, labels, splits
  - `models.py` - LLM loading, token placement
  - `prompts.py` - closed-book, verbalized, P(True) prompts
  - `generate.py` - batched greedy generation
  - `hidden.py` - TBG/SLT hidden state extraction
  - `sampling.py` - N sampled answers
  - `entailment.py` - DeBERTa MNLI clustering
  - `signals/` - entropy, semantic_entropy, consistency, verbalized, ptrue
  - `probes.py` - logistic regression probes
  - `metrics.py` - AUROC, bootstrap, ECE, Brier
  - `costs.py` - forward-pass counters, wall-clock timers
  - `plots.py` - matplotlib figures
  - `tables.py` - LaTeX/CSV tables
- `configs/` - YAML configs
- `scripts/` - CLI entry points
- `notebooks/` - generated .ipynb files
- `tests/` - pytest CPU tests, mocks
- `results/` - output directory

## How to Run Tests
```bash
cd question-only-probes-multihop
python -m pytest tests/ -v
```
Tests run on CPU with mocks; no model downloads. Should complete in < 2 min.

## Never Hardcode Results
All numbers must come from code that was run. Tables, figures, and notebooks
derive from computed signals and probes - never manually typed values.

## Checkpoint / Resume Rule
Every long stage must `append` to JSONL / shard files and resume exactly where
it stopped. The manifest JSON (config hash, git commit, GPU names, start/end
time) is written at the end of each run. If a stage is killed and restarted,
it must pick up from the last saved record.

## T4 Constraints (2 Tesla T4, 16 GB each)
- Load models in `float16` (T4 has NO native bfloat16)
- Use `attn_implementation="sdpa"` (no flash-attn, no bitsandbytes unless fallback)
- LLM on `cuda:0`, NLI entailment model on `cuda:1` when two GPUs exist
- Fall back gracefully to single GPU or CPU if OOM or only one GPU available

## Signals are Always Oriented as Error Scores
Higher score = more likely wrong. This is enforced once in `signals/` so the
evaluation code is uniform across all methods.

## Add a Test with Every New Function
Every new function should have a corresponding test in `tests/` that:
- Runs on CPU with mocks
- Uses a fixed seed for reproducibility
- Does not download models or data

# Running on Kaggle
1. Enable internet + GPU T4 x2
2. Add HF_TOKEN secret via `kaggle_secrets.UserSecretsClient`
3. Run notebooks 00-07 in order
4. Results go to `/kaggle/working/results/`