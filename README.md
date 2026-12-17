# Does Reading the Question Transfer? Pre-Generation Probes for Hallucination Detection on Multi-Hop QA

**Abstract.** A language model answers a multi-hop question wrongly or correctly, and we
ask whether that outcome is predictable *before the model writes a single answer token*.
We train a linear probe on the hidden state at the final token of a fully templated,
closed-book TriviaQA prompt (the **TBG** probe) and apply it, frozen, to closed-book
HotpotQA, 2WikiMultiHopQA and MuSiQue-Ans. We compare its AUROC and its measured cost
against the post-generation SLT probe and against mean token log-probability, mean token
entropy, discrete semantic entropy (N=10), self-consistency, verbalized confidence and
P(True). Every number in the paper is produced by this repository: tables, figures,
LaTeX macros and the results block below are all generated from files written by the
pipeline, never typed by hand.

## Research question and hypotheses

**Does reading the question transfer?** If a probe can tell, from the question alone,
whether a closed-book model is about to answer wrongly, that probe is cheap (one forward
pass, no generation) and portable across datasets.

* **H1 (signal).** The TBG vector carries a real correctness signal in-domain:
  AUROC on TriviaQA test is above chance.
* **H2 (transfer).** A TriviaQA-trained TBG probe keeps some of that signal on
  multi-hop questions, but loses AUROC relative to an in-domain probe trained on the
  target set — the **transfer gap**.
* **H3 (cost).** The TBG probe is the cheapest detector by a wide margin:
  one prompt forward pass and zero generated tokens per question, and no NLI model.

The paper reports whatever these measurements show; nothing here assumes the answer.

## Method

Notation: `x` is a question, `a` its greedy answer, `h_TBG` the hidden state at the last
prompt token, `h_SLT` the hidden state at the last answer token before EOS. The single
source of every LaTeX formula below is [`src/qprobe/formulas.py`](src/qprobe/formulas.py),
rendered to [`docs/formulas.md`](docs/formulas.md) and `paper_assets/formulas.tex`.

**Discrete semantic entropy** over N sampled answers, clustered by bidirectional NLI
entailment (DeBERTa-MNLI, both directions required):

$$
H_{\mathrm{SE}}(x) = -\sum_{k=1}^{K}p(C_k\mid x)\log p(C_k\mid x),\qquad
p(C_k\mid x) = \frac{1}{N}\sum_{j=1}^{N}\mathbf{1}\!\left[s_j\in C_k\right]
$$

**Self-consistency** is the fraction of the N samples that cluster with the *greedy*
answer (the greedy answer joins the clustering but is not counted):

$$
\mathrm{SC}(x) = \frac{1}{N}\sum_{j=1}^{N}\mathbf{1}\!\left[s_j\in C(a_{\mathrm{greedy}})\right],\qquad E_{\mathrm{SC}}(x) = 1-\mathrm{SC}(x)
$$

**The question-only probe** is logistic regression on the standardized TBG hidden state;
the scaler is fitted on the probe-training split only, and the layer is chosen on the
TriviaQA validation split only:

$$
p(\mathrm{wrong}\mid x) = \sigma\!\left(w^{\top}z+b\right),\qquad
z = \frac{h_{\mathrm{TBG}}^{(\ell)}-\mu_{\mathrm{train}}}{\mathrm{sd}_{\mathrm{train}}}
$$

$$
\min_{w,b}\;\frac{1}{2}\lVert w\rVert_2^2 + C\sum_{i=1}^{n}\log\!\left(1+\exp\!\left(-y_i\left(w^{\top}z_i+b\right)\right)\right)
$$

**Detection metrics.** Every score is an *error* score (higher = more likely wrong) and
labels are `1 = wrong`; ties get half credit:

$$
\mathrm{AUROC} = \Pr\!\left(s_{\mathrm{wrong}} > s_{\mathrm{right}}\right) + \tfrac{1}{2}\Pr\!\left(s_{\mathrm{wrong}} = s_{\mathrm{right}}\right)
$$

$$
\mathrm{ECE} = \sum_{b=1}^{B}\frac{\lvert B_b\rvert}{n}\left\lvert\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right\rvert
\qquad
\mathrm{BS} = \frac{1}{n}\sum_{i=1}^{n}\left(p_i-y_i\right)^2
$$

Platt scaling `\hat{p}_i = \sigma(a s_i + b)` is fitted by maximum likelihood on the
TriviaQA **validation** split only, and applied unchanged to every test set.

**Cost and transfer gap** (measured wall-clock and forward-pass counters):

$$
\Delta_{\mathcal{D}} = \mathrm{AUROC}_{\mathrm{in\text{-}domain}}(\mathcal{D}) - \mathrm{AUROC}_{\mathrm{transfer}}(\mathcal{D})
$$

**TBG versus SLT.** TBG is read at the last token of the fully templated prompt,
including the assistant-turn header, before any answer token exists; causal attention
makes it independent of the answer (verified by a test against a real tiny model). SLT
is read at the last answer token before EOS.

## Pipeline

![QProbe pipeline](docs/diagrams/pipeline.png)

The same code path drives the CLI and the Kaggle notebooks
(`qprobe.pipeline`): `prepare → generate → sample → verbalized → probes → evaluate →
figures → paper`.

## Repository layout

```text
configs/            default.yaml (split sizes, probes, sampling, entailment, costs), models.yaml
src/qprobe/         package
  config.py         strict YAML config + hash (unknown keys are errors)
  utils.py          seeding, JSONL resume, manifests, atomic writes
  data/             loaders (TriviaQA/HotpotQA/2Wiki/MuSiQue), labels, splits
  prompts.py        closed-book, verbalized-confidence and P(True) prompts
  models.py         fp16/sdpa loading, device placement, chat-template rendering
  generate.py       batched greedy generation with per-token log-probs and entropy
  hidden.py         TBG / SLT extraction (prompt-only TBG; concatenated token ids)
  sampling.py       N sampled answers
  entailment.py     DeBERTa-MNLI bidirectional clustering (batched, cached)
  signals/          entropy, semantic entropy, consistency, verbalized, P(True)
  probes.py         logistic probes; train-only scaler, validation-only C and layer
  metrics.py        AUROC, bootstrap CI, AURAC, selective accuracy, ECE, Brier, Platt
  costs.py          forward-pass counters and wall-clock timers
  pipeline.py       the eight resumable stages
  plots.py tables.py formulas.py diagrams.py values.py paper.py
scripts/            run_stage.py, make_notebooks.py, make_paper_assets.py, verify_setup.py, kaggle_run.sh
notebooks/          00..07, generated by scripts/make_notebooks.py
tests/              CPU tests (integration marker for the tiny-model checks)
docs/               KAGGLE.md, formulas.md, diagrams/
paper/              main.tex skeleton + references.bib
results/            outputs (generated; only .gitkeep is committed)
```

## Local quick start

```bash
pip install -e ".[gpu]"      # or: pip install -e ".[gpu,dev]"
python -m pytest             # CPU, no downloads, ~30 s
python scripts/run_stage.py --smoke --dry-run   # wiring only, no model
python scripts/run_stage.py --smoke             # 20 questions/dataset, N=3 (needs a GPU/CPU model)
python scripts/run_stage.py --all                # full pipeline
```

Paths are resolved from the repository root, so the commands work from any directory.
`--resume/--no-resume` controls stage resumption (default: resume).

## Running on Kaggle

See [`docs/KAGGLE.md`](docs/KAGGLE.md) for the exact settings (Accelerator **GPU T4 x2**,
Internet **On**, optional `HF_TOKEN` secret). One cell, after cloning:

```bash
bash scripts/kaggle_run.sh --smoke     # then run without --smoke for the paper run
```

## Map of outputs to the paper

| Paper element | File written by the code |
|---|---|
| Eq. (mean log-prob, token entropy, semantic entropy, self-consistency, P(True), probe, AUROC, ECE, Brier, Platt, AURAC, selective accuracy, transfer gap) | `paper_assets/formulas.tex` (from `src/qprobe/formulas.py`) |
| Pipeline / token-position / experiment-design diagrams | `docs/diagrams/*.svg,pdf,png` → `paper_assets/diagrams/` |
| AUROC table + bootstrap CIs | `paper_assets/tables/auroc.tex` / `.csv` ← `results/metrics/*.json` |
| Cost table (forward passes, measured seconds/question) | `paper_assets/tables/cost.tex` ← `results/costs.json` |
| Transfer-gap table | `paper_assets/tables/transfer_gap.tex` ← `results/metrics/*.json` |
| Accuracy table | `paper_assets/tables/accuracy.tex` |
| AUROC by MuSiQue hop count | `paper_assets/tables/auroc_by_hops.tex` |
| Grouped AUROC bars, AUROC-by-layer, transfer gap, hops, selective accuracy, cost-vs-AUROC, reliability, accuracy-by-dataset | `paper_assets/figures/*.png` (300 dpi) and `*.pdf` ← `results/metrics/`, `results/probes/`, `results/costs.json` |
| Every number quoted in prose | `paper_assets/values.tex` as `\Val...` macros + `values.json` |
| Overleaf upload | the self-contained `paper_assets/` folder and `paper_assets.zip` (see `README_UPLOAD.txt`) |
| README results table | the block below, filled by `scripts/make_paper_assets.py` |

## Reproducibility

* **Seeds.** `seed: 42` in `configs/default.yaml` seeds Python, NumPy and torch; split
  assignment is a seeded hash of the example id, so it is independent of load order.
  The bootstrap resamples questions with a fixed seed.
* **Manifests.** Every stage writes `results/manifests/<stage>.json` with the config
  hash, git commit, package versions, GPU names, start/end time and status.
* **Resume.** Long stages append to JSONL; a rerun repairs a truncated final line,
  skips ids already present and never duplicates or drops a record (tested).
* **No leaked labels.** The scaler is fitted on train only, `C` and the layer are
  chosen on validation only, and the transfer function has no label argument. Tests
  fail if any of these change.
* **Fallbacks.** float16 on GPU with `attn_implementation="sdpa"`; non-finite logits or
  hidden states raise and trigger a float32 retry (or a loud abort), and NaN features
  are never written. On one GPU the NLI model shares `cuda:0`; with none, everything
  runs on CPU.

<!-- RESULTS:START -->
**No results yet.** Run the notebooks (or `python scripts/run_stage.py --all`);
this block is filled only by `python scripts/make_paper_assets.py`.
<!-- RESULTS:END -->

## Datasets and models

All dataset ids and schemas were verified against the Hugging Face Hub:

| Dataset | Source used | Verified fields |
|---|---|---|
| TriviaQA [joshi2017triviaqa](paper/references.bib) | `mandarjoshi/trivia_qa`, `rc.nocontext` | `question`, `answer.{value,aliases,normalized_*}` |
| HotpotQA [yang2018hotpotqa](paper/references.bib) | `hotpotqa/hotpot_qa`, `distractor` | `id`, `question`, `answer`, `type` (bridge/comparison) |
| 2WikiMultiHopQA [ho2020constructing](paper/references.bib) | `framolfese/2WikiMultihopQA` (parquet; the official `xanhho` repo is a loading script that `datasets>=3` refuses to run) | `id`, `question`, `answer`, `type`, `evidences` |
| MuSiQue-Ans [trivedi2022musique](paper/references.bib) | `dgslibisey/MuSiQue` (train/validation only; no public test answers) | `id`, `question`, `answer`, `answer_aliases`, `answerable` |

Models: `Qwen/Qwen2.5-3B-Instruct` [qwen2024qwen25](paper/references.bib) by default, with
`microsoft/Phi-3.5-mini-instruct` [abdin2024phi3](paper/references.bib) as a fallback; the NLI model is
`microsoft/deberta-large-mnli` [he2021deberta](paper/references.bib). `meta-llama/Llama-3.2-3B-Instruct`
[meta2024llama32](paper/references.bib) is registered but gated. Bibliography: [`paper/references.bib`](paper/references.bib).

## Known issues

* **2WikiMultiHopQA** has no hop-count field, so `hops` is `None` for it; only MuSiQue
  is broken down by hop count (2/3/4), parsed from its `2hop__`/`3hop__` ids.
* **MuSiQue** publishes no public test answers; all three splits are carved from the
  answerable training pool.
* **HotpotQA** contains no yes/no items, so the yes/no filter is vacuous for it; it is
  active for 2WikiMultihopQA and MuSiQue. Yes/no detection uses the gold answer.
* **Llama-3.2-3B-Instruct** is gated: its model card could not be read without an
  access token, so `references.bib` contains only the repository reference for it, not
  a technical-report citation.
* **LaTeX compilation** is attempted with `latexmk` inside the bundle folder; when it
  is absent, `make_paper_assets.py` prints `LaTeX compile: SKIPPED (...)` and exits 0.
  A failing compile in a bundle that does have `latexmk` exits non-zero.
* **The bundle is self-contained**: `main.tex`, `references.bib`, `formulas.tex`,
  `values.tex`, `figures/`, `diagrams/` and `tables/` all live in one folder, with
  `\input`/`\includegraphics` paths relative to it. `paper/main.tex` is the same
  skeleton and contains no typed result numbers.
* **`paper_assets/` is empty on a fresh checkout** until real results exist; the demo
  build (`scripts/make_paper_assets.py --demo`) writes loudly-labelled synthetic assets
  to `paper_assets_demo/` and `results_demo/` instead, and real mode refuses to run
  while files are missing.

## License

MIT — see [LICENSE](LICENSE).