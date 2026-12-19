"""Build every paper asset from results files (or from clearly-labelled demo data).

Real mode
    ``build_assets(results_dir="results")`` refuses to run (listing the missing
    files) until real scores exist, and never reads or writes the demo folders.

Smoke mode
    When the results directory's ``run_meta.json`` says ``mode == "smoke"``,
    assets go to ``paper_assets_smoke/``, every figure is watermarked
    "SMOKE RUN, NOT RESULTS", ``values.tex`` sets ``\\SmokeMode{1}``, and the
    README results block is never touched.

Demo mode
    ``build_assets(demo=True)`` fabricates *clearly synthetic* inputs under
    ``results_demo/``, writes assets under ``paper_assets_demo/``, watermarks
    every figure "SYNTHETIC DEMO, NOT RESULTS" and sets ``\\DemoMode{1}`` in
    ``values.tex``. It is the CPU proof that formulas, diagrams, figures,
    tables and values all generate.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import diagrams, formulas, plots, tables
from . import values as values_mod
from .config import REPO_ROOT
from .metrics import reliability_data

DEMO_DIR_NAME = "results_demo"
DEMO_ASSETS_NAME = "paper_assets_demo"
DEMO_WATERMARK = "SYNTHETIC DEMO, NOT RESULTS"
SMOKE_DIR_NAME = "results_smoke"
SMOKE_ASSETS_NAME = "paper_assets_smoke"
SMOKE_WATERMARK = "SMOKE RUN, NOT RESULTS"
RUN_META_FILENAME = "run_meta.json"

# The paper skeleton. It lives *inside* the bundle (and is committed as
# paper/main.tex) and every path below is relative to the bundle root, so the
# folder can be uploaded to Overleaf (or compiled locally) as-is.
# `values` stays in the preamble (the title/macros are used early); `formulas`
# is moved into Method, where the equations belong.
MAIN_TEX_TEMPLATE = r"""% Self-contained paper bundle -- generated layout, no typed results.
% Upload this folder (or <bundle>.zip) to Overleaf and compile main.tex:
%   main.tex  references.bib  formulas.tex  values.tex
%   figures/  diagrams/  tables/
\documentclass[11pt]{article}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\graphicspath{{figures/}{diagrams/}}

\input{values}

\title{Does Reading the Question Transfer? Pre-Generation Probes for
Hallucination Detection on Multi-Hop QA}
\author{}
\date{}

\begin{document}
\maketitle

\section{Introduction}
% Cite \Val... macros from values.tex for every number; never type a result.
Prior work probes post-generation hidden states \cite{kossen2024semantic,azaria2023internal,orgad2024llms}
and uses sampling-based uncertainty \cite{kuhn2023semantic,farquhar2024detecting,manakul2023selfcheckgpt} or
self-reported confidence \cite{tian2023just,kadavath2022language}.
We ask whether a probe read \emph{before} any answer token exists transfers across
multi-hop datasets \cite{yang2018hotpotqa,ho2020constructing,trivedi2022musique}.

\section{Method}
\input{formulas}
\input{tables/accuracy}

\section{Results}
\begin{figure}[!ht]
  \centering
  \includegraphics[width=\linewidth]{auroc_bars.pdf}
  \caption{AUROC per detector and test set.}
\end{figure}

\input{tables/auroc}
\input{tables/transfer_gap}
\input{tables/cost}

\section{Conclusion}

\bibliographystyle{plain}
\bibliography{references}

\end{document}
"""

METHODS: Tuple[str, ...] = (
    "tbg_probe",
    "slt_probe",
    "mean_logprob",
    "token_entropy",
    "semantic_entropy",
    "self_consistency",
    "verbalized_confidence",
    "ptrue",
)
DATASETS: Tuple[str, ...] = ("triviaqa", "hotpotqa", "twikimultihop", "musique")
SPLITS: Tuple[str, ...] = ("train", "val", "test")


@dataclass
class AssetOutputs:
    """Paths written by :func:`build_assets`."""

    root: Path
    written: Dict[str, Any] = field(default_factory=dict)

    def add(self, key: str, path: Any) -> None:
        self.written[key] = path

    def to_dict(self) -> Dict[str, Any]:
        def clean(value: Any) -> Any:
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {key: clean(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [clean(item) for item in value]
            return value

        return {key: clean(value) for key, value in self.written.items()}


# --------------------------------------------------------------------------- #
# Real assets
# --------------------------------------------------------------------------- #


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def results_mode(results_dir: Path | str) -> Optional[str]:
    """Return ``run_meta.json``'s ``mode`` (``None`` when absent or unreadable).

    The build's mode is read from the results themselves -- never guessed from a
    CLI flag -- so a smoke tree can never be reported as a real run.
    """
    path = Path(results_dir) / RUN_META_FILENAME
    if not path.exists():
        return None
    try:
        payload = _load_json(path)
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(payload, dict):
        return None
    mode = payload.get("mode")
    return str(mode) if mode is not None else None


def _metric_payloads(results_dir: Path, datasets: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    payloads: Dict[str, Dict[str, Any]] = {}
    for dataset in datasets:
        path = results_dir / "metrics" / f"{dataset}.json"
        if path.exists():
            payloads[dataset] = _load_json(path)
    return payloads


def _probe_payloads(results_dir: Path, datasets: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    payloads: Dict[str, Dict[str, Any]] = {}
    for dataset in datasets:
        path = results_dir / "probes" / f"{dataset}.json"
        if path.exists():
            payloads[dataset] = _load_json(path)
    return payloads


def _label_note(*, demo: bool, smoke: bool) -> str:
    """Caption suffix that keeps non-final tables from looking like results."""
    if demo:
        return " SYNTHETIC DEMO -- NOT RESULTS."
    if smoke:
        return " SMOKE RUN -- NOT FINAL RESULTS."
    return ""


def _write_tables(
    payloads: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
    *,
    demo: bool,
    smoke: bool = False,
) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = list(payloads)
    methods = [m for m in METHODS if any(m in payloads[d].get("methods", {}) for d in datasets)]
    demo_note = _label_note(demo=demo, smoke=smoke)

    auroc_results = {
        dataset: {
            method: payloads[dataset]["methods"][method]
            for method in methods
            if method in payloads[dataset].get("methods", {})
        }
        for dataset in datasets
    }
    written: Dict[str, Path] = {}
    written["auroc_tex"] = tables.write_tex(
        out_dir / "auroc.tex",
        tables.auroc_table(
            auroc_results,
            datasets=datasets,
            methods=methods,
            labels=plots.LABELS,
            caption="Hallucination detection AUROC per method and test set." + demo_note,
        ),
    )
    auroc_rows = [
        {
            "dataset": dataset,
            "method": method,
            **{
                key: record.get(key)
                for key in ("auroc", "ci_lower", "ci_upper", "aurac", "ece", "brier", "n")
            },
        }
        for dataset in datasets
        for method, record in auroc_results[dataset].items()
    ]
    written["auroc_csv"] = tables.write_csv(
        out_dir / "auroc.csv",
        auroc_rows,
        ["dataset", "method", "auroc", "ci_lower", "ci_upper", "aurac", "ece", "brier", "n"],
    )

    gap_rows = [gap for payload in payloads.values() for gap in payload.get("transfer_gaps", [])]
    if gap_rows:
        written["gap_tex"] = tables.write_tex(
            out_dir / "transfer_gap.tex",
            tables.transfer_gap_table(
                gap_rows,
                caption="Transfer gap of the TriviaQA-trained TBG probe." + demo_note,
            ),
        )
        written["gap_csv"] = tables.write_csv(
            out_dir / "transfer_gap.csv",
            gap_rows,
            ["dataset", "in_domain_auroc", "transfer_auroc", "gap"],
        )

    accuracy_rows = [
        {
            "dataset": dataset,
            "n_questions": payload.get("n_questions", 0),
            "accuracy": payload.get("accuracy"),
            "n_wrong": payload.get("n_wrong", 0),
        }
        for dataset, payload in payloads.items()
    ]
    written["accuracy_tex"] = tables.write_tex(
        out_dir / "accuracy.tex",
        tables.dataset_summary_table(
            accuracy_rows,
            caption="Closed-book accuracy of the greedy answer." + demo_note,
        ),
    )
    written["accuracy_csv"] = tables.write_csv(
        out_dir / "accuracy.csv",
        accuracy_rows,
        ["dataset", "n_questions", "accuracy", "n_wrong"],
    )

    hops = {
        dataset: payload["auroc_by_hops"]
        for dataset, payload in payloads.items()
        if payload.get("auroc_by_hops")
    }
    if hops:
        dataset = sorted(hops)[0]
        written["hops_tex"] = tables.write_tex(
            out_dir / "auroc_by_hops.tex",
            tables.hops_table(
                hops[dataset],
                caption="AUROC by MuSiQue hop count." + demo_note,
                labels=plots.LABELS,
            ),
        )
    return written


def _write_cost_table(
    results_dir: Path,
    out_dir: Path,
    datasets: Sequence[str],
    *,
    demo: bool,
    smoke: bool = False,
) -> Optional[Path]:
    path = results_dir / "costs.json"
    if not path.exists():
        return None
    payload = _load_json(path)
    rows = payload.get("rows", [])
    if not rows:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    note = _label_note(demo=demo, smoke=smoke)
    tables.write_tex(
        out_dir / "cost.tex",
        tables.cost_table(
            rows,
            caption="Measured detection cost per question." + note,
            labels=plots.LABELS,
        ),
    )
    tables.write_csv(
        out_dir / "cost.csv",
        rows,
        [
            "method",
            "dataset",
            "n_questions",
            "forward_passes",
            "generated_tokens",
            "seconds",
            "forward_passes_per_question",
            "generated_tokens_per_question",
            "seconds_per_question",
            "gpu_memory_peak_mb",
            "measured",
        ],
    )
    return out_dir / "cost.tex"


def _render_real_figures(
    results_dir: Path,
    figures_out: Path,
    datasets: Sequence[str],
    *,
    demo: bool,
    smoke: bool = False,
) -> List[Path]:
    watermark = DEMO_WATERMARK if demo else (SMOKE_WATERMARK if smoke else None)
    payloads = _metric_payloads(results_dir, datasets)
    written: List[Path] = []

    auroc_bars = {
        dataset: {
            method: {
                "auroc": record.get("auroc"),
                "ci_lower": record.get("ci_lower"),
                "ci_upper": record.get("ci_upper"),
            }
            for method, record in payload["methods"].items()
            if record.get("auroc") is not None
        }
        for dataset, payload in payloads.items()
    }
    auroc_bars = {d: m for d, m in auroc_bars.items() if m}
    if auroc_bars:
        written += plots.plot_auroc_bars(auroc_bars, figures_out / "auroc_bars", watermark=watermark)

    probes = _probe_payloads(results_dir, datasets)
    curves = {}
    for dataset, payload in probes.items():
        per = {}
        for kind, method in (("tbg", "tbg_probe"), ("slt", "slt_probe")):
            record = payload.get(kind)
            if record and record.get("layer_curve"):
                per[method] = {int(k): float(v) for k, v in record["layer_curve"].items()}
        if per:
            curves[dataset] = per
    if curves:
        written += plots.plot_auroc_by_layer(curves, figures_out / "auroc_by_layer", watermark=watermark)

    gaps = [gap for payload in payloads.values() for gap in payload.get("transfer_gaps", [])]
    if gaps:
        written += plots.plot_transfer_gap(gaps, figures_out / "transfer_gap", watermark=watermark)

    hops = {d: p["auroc_by_hops"] for d, p in payloads.items() if p.get("auroc_by_hops")}
    if hops:
        dataset = sorted(hops)[0]
        written += plots.plot_hops_auroc(hops[dataset], figures_out / "auroc_by_hops", watermark=watermark)

    selective = {}
    for dataset, payload in payloads.items():
        per = {}
        for method, record in payload["methods"].items():
            curve = {
                float(key.split("@")[1]): value
                for key, value in record.items()
                if key.startswith("selective_accuracy@") and value is not None
            }
            if curve:
                per[method] = curve
        if per:
            selective[dataset] = per
    if selective:
        written += plots.plot_selective_accuracy(
            selective, figures_out / "selective_accuracy", watermark=watermark
        )

    reliability = {}
    for dataset in datasets:
        path = results_dir / "metrics" / f"{dataset}_reliability.json"
        if path.exists():
            reliability[dataset] = _load_json(path)
    if reliability:
        written += plots.plot_reliability(reliability, figures_out / "reliability", watermark=watermark)

    cost_path = results_dir / "costs.json"
    if cost_path.exists():
        rows = []
        for row in _load_json(cost_path).get("rows", []):
            auroc_value = (
                payloads.get(row["dataset"], {}).get("methods", {}).get(row["method"], {}).get("auroc")
            )
            seconds = row.get("seconds_per_question")
            if auroc_value is None or seconds is None or not np.isfinite(seconds):
                continue
            rows.append({**row, "auroc": auroc_value})
        if rows:
            written += plots.plot_cost_vs_auroc(rows, figures_out / "cost_vs_auroc", watermark=watermark)

    accuracy = {d: p["accuracy"] for d, p in payloads.items() if p.get("accuracy") is not None}
    if accuracy:
        written += plots.plot_dataset_accuracy(
            accuracy,
            {d: p.get("n_questions", 0) for d, p in payloads.items()},
            figures_out / "accuracy_by_dataset",
            watermark=watermark,
        )
    return written


def _copy_figures(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.png", "*.pdf"):
        for path in source.glob(pattern):
            shutil.copyfile(path, target / path.name)


def _write_main_tex(bundle_dir: Path) -> Path:
    """Write ``main.tex`` at the root of the self-contained bundle."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    main = bundle_dir / "main.tex"
    main.write_text(MAIN_TEX_TEMPLATE, encoding="utf-8", newline="\n")
    return main


def _write_references_bib(bundle_dir: Path, repo_root: Path) -> Path:
    """Copy ``paper/references.bib`` into the bundle (placeholder if absent)."""
    target = bundle_dir / "references.bib"
    source = Path(repo_root) / "paper" / "references.bib"
    if source.exists():
        target.write_bytes(source.read_bytes())
    else:
        target.write_text(
            "% Placeholder references.bib (the real one is paper/references.bib).\n",
            encoding="utf-8",
            newline="\n",
        )
    return target


def _write_bundle_readme(out_dir: Path, *, demo: bool, smoke: bool = False) -> Path:
    readme = out_dir / "README_UPLOAD.txt"
    if demo:
        label = f"{DEMO_WATERMARK} (demo assets)"
    elif smoke:
        label = f"{SMOKE_WATERMARK} (smoke-run assets)"
    else:
        label = "Paper assets"
    readme.write_text(
        f"{label}\n"
        "====================\n\n"
        "This folder is a single, self-contained Overleaf bundle:\n"
        "  main.tex  references.bib  formulas.tex  values.tex\n"
        "  figures/  diagrams/  tables/\n\n"
        "How to use it:\n"
        f"  1. Upload this whole folder (or upload {out_dir.name}.zip and let\n"
        "     Overleaf unpack it); compile main.tex from the folder root.\n"
        "     Every \\input and \\includegraphics path is relative to it.\n"
        "  2. formulas.tex is \\input from the Method section, values.tex from\n"
        "     the preamble. Tables are under tables/, figures under figures/ and\n"
        "     diagrams under diagrams/ (folders on \\graphicspath).\n\n"
        "Every macro in values.tex and every table cell was generated by\n"
        "`python scripts/make_paper_assets.py`; do not edit them by hand.\n",
        encoding="utf-8",
        newline="\n",
    )
    return readme


def _zip_dir(source: Path, target: Path) -> Path:
    """Zip a directory with fixed timestamps (reproducible archive)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            arcname = Path(source.name) / path.relative_to(source)
            info = zipfile.ZipInfo(str(arcname), date_time=(2024, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    return target


def _compile_if_available(bundle_dir: Path) -> Dict[str, Any]:
    """Compile ``main.tex`` with latexmk in the bundle; ``skipped`` without it.

    Demo and real modes use the same layout, so the same command proves either
    bundle. Output goes to a temporary ``-outdir`` so compiling never litters
    the bundle that is uploaded to Overleaf.
    """
    import shutil as _shutil
    import subprocess
    import tempfile

    engine = _shutil.which("latexmk")
    if engine is None:
        return {"status": "skipped", "reason": "latexmk not found on PATH"}
    outdir = tempfile.mkdtemp(prefix="qprobe_latex_")
    try:
        result = subprocess.run(
            [
                engine,
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-outdir={outdir}",
                "main.tex",
            ],
            cwd=Path(bundle_dir),
            capture_output=True,
            text=True,
            timeout=300,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        _shutil.rmtree(outdir, ignore_errors=True)
        return {"status": "skipped", "reason": f"{type(exc).__name__}: {exc}"}
    produced_pdf = (Path(outdir) / "main.pdf").exists()
    payload: Dict[str, Any] = {
        "status": "ok" if result.returncode == 0 and produced_pdf else "failed",
        "returncode": result.returncode,
        "engine": engine,
    }
    if payload["status"] != "ok":
        log = (result.stdout or "") + (result.stderr or "")
        payload["log_tail"] = "\n".join(log.splitlines()[-25:])
    _shutil.rmtree(outdir, ignore_errors=True)
    return payload


# --------------------------------------------------------------------------- #
# Demo data
# --------------------------------------------------------------------------- #


def _demo_payloads(seed: int = 7) -> Dict[str, Dict[str, Any]]:
    """Deterministic *synthetic* results; labels say so everywhere."""
    rng = np.random.default_rng(seed)
    base = {
        "triviaqa": 0.80,
        "hotpotqa": 0.70,
        "twikimultihop": 0.68,
        "musique": 0.72,
    }
    offsets = {
        "tbg_probe": 0.00,
        "slt_probe": 0.05,
        "mean_logprob": 0.02,
        "token_entropy": 0.03,
        "semantic_entropy": 0.06,
        "self_consistency": 0.04,
        "verbalized_confidence": -0.03,
        "ptrue": 0.01,
    }
    payloads: Dict[str, Dict[str, Any]] = {}
    for dataset in DATASETS:
        n = 200
        accuracy = float(np.clip(base[dataset] - 0.15 + rng.normal(0, 0.01), 0, 1))
        methods_payload: Dict[str, Any] = {}
        for method in METHODS:
            auroc = float(np.clip(base[dataset] + offsets[method] + rng.normal(0, 0.012), 0.5, 0.99))
            half = float(abs(rng.normal(0.035, 0.006)))
            record: Dict[str, Any] = {
                "auroc": auroc,
                "ci_lower": float(max(0.0, auroc - half)),
                "ci_upper": float(min(1.0, auroc + half)),
                "aurac": float(np.clip(1 - auroc, 0, 1)),
                "n": n,
                "n_wrong": int(round(n * (1 - accuracy))),
                "n_excluded_nonfinite": 0,
                "ci_includes_chance": bool(auroc - half <= 0.5 <= auroc + half),
            }
            for coverage in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
                record[f"selective_accuracy@{coverage:g}"] = float(
                    np.clip(accuracy + (coverage - 1.0) * (auroc - 0.5) * -0.6, 0, 1)
                )
            if method in ("tbg_probe", "slt_probe"):
                record["ece"] = float(abs(rng.normal(0.05, 0.01)))
                record["brier"] = float(abs(rng.normal(0.16, 0.01)))
                record["calibration"] = "platt(triviaqa_val)"
            methods_payload[method] = record
        transfer = methods_payload["tbg_probe"]["auroc"]
        in_domain = float(min(0.99, transfer + abs(rng.normal(0.06, 0.01))))
        payload: Dict[str, Any] = {
            "dataset": dataset,
            "split": "test",
            "n_questions": n,
            "n_wrong": int(round(n * (1 - accuracy))),
            "accuracy": accuracy,
            "methods": methods_payload,
            "failure_counts": {method: 0 for method in METHODS},
            "transfer_gaps": [
                {
                    "dataset": dataset,
                    "in_domain_auroc": in_domain,
                    "transfer_auroc": transfer,
                    "gap": in_domain - transfer,
                }
            ],
            "auroc_by_hops": {},
        }
        if dataset == "musique":
            payload["auroc_by_hops"] = {
                method: {
                    hop: float(
                        np.clip(
                            base[dataset] + offsets[method] - 0.02 * (hop - 2) + rng.normal(0, 0.01),
                            0.5,
                            0.99,
                        )
                    )
                    for hop in (2, 3, 4)
                }
                for method in ("tbg_probe", "slt_probe", "semantic_entropy")
            }
        payloads[dataset] = payload
    return payloads


def _demo_probe_payloads(seed: int = 11) -> Dict[str, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    payloads: Dict[str, Dict[str, Any]] = {}
    for dataset in DATASETS:
        entry: Dict[str, Any] = {"dataset": dataset}
        for kind, base in (("tbg", 0.70), ("slt", 0.75)):
            curve = {
                str(layer): float(np.clip(base + 0.15 * (layer / 27) + rng.normal(0, 0.01), 0.5, 0.99))
                for layer in (10, 13, 16, 19, 22, 25, 27)
            }
            entry[kind] = {
                "layer": int(max(curve, key=curve.get)),
                "layer_curve": curve,
                "C": 1.0,
                "val_auroc": max(curve.values()),
                "train_auroc": min(0.99, max(curve.values()) + 0.02),
                "n_train": 200,
                "n_val": 50,
                "coef": [],
                "intercept": 0.0,
                "scaler_mean": [],
                "scaler_scale": [],
            }
        payloads[dataset] = entry
    return payloads


def _demo_costs(seed: int = 13) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    base_seconds = {
        "tbg_probe": 0.02,
        "slt_probe": 0.03,
        "mean_logprob": 0.05,
        "token_entropy": 0.05,
        "semantic_entropy": 0.5,
        "self_consistency": 0.45,
        "verbalized_confidence": 0.12,
        "ptrue": 0.04,
    }
    base_passes = {
        "tbg_probe": 1.0,
        "slt_probe": 1.0,
        "mean_logprob": 6.0,
        "token_entropy": 6.0,
        "semantic_entropy": 60.0,
        "self_consistency": 60.0,
        "verbalized_confidence": 12.0,
        "ptrue": 1.0,
    }
    entries = []
    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            seconds = float(base_seconds[method] * (1 + rng.normal(0, 0.05)))
            entry = {
                "method": method,
                "dataset": dataset,
                "n_questions": 200,
                "forward_passes": int(base_passes[method] * 200),
                "generated_tokens": int(base_passes[method] * 200),
                "seconds": seconds * 200,
                "forward_passes_per_question": base_passes[method],
                "generated_tokens_per_question": base_passes[method],
                "seconds_per_question": seconds,
                # Demo has no GPU measurement; never fabricate a memory number.
                "gpu_memory_peak_mb": None,
                "measured": True,
            }
            entries.append(entry)
            rows.append(entry)
    return {"entries": entries, "rows": rows}


def _demo_reliability(seed: int = 17) -> Dict[str, Dict[str, List[float]]]:
    rng = np.random.default_rng(seed)
    out = {}
    for dataset in DATASETS:
        probs = np.clip(np.sort(rng.uniform(0.05, 0.95, 200)), 0.01, 0.99)
        labels = (rng.uniform(size=200) < probs).astype(int)
        out[dataset] = reliability_data(probs, labels)
    return out


def write_demo_results(demo_dir: Path | str) -> Path:
    """Write the synthetic demo results tree (same layout as the real one)."""
    demo = Path(demo_dir)
    for sub in ("metrics", "probes", "features"):
        (demo / sub).mkdir(parents=True, exist_ok=True)
    payloads = _demo_payloads()
    for dataset, payload in payloads.items():
        (demo / "metrics" / f"{dataset}.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    for dataset, payload in _demo_probe_payloads().items():
        (demo / "probes" / f"{dataset}.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    (demo / "costs.json").write_text(json.dumps(_demo_costs(), indent=2) + "\n", encoding="utf-8")
    (demo / "platt.json").write_text(
        json.dumps({"a": 1.0, "b": -0.5, "n_val": 50}, indent=2) + "\n", encoding="utf-8"
    )
    for dataset, payload in _demo_reliability().items():
        (demo / "metrics" / f"{dataset}_reliability.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    (demo / "SYNTHETIC_NOTICE.txt").write_text(
        f"{DEMO_WATERMARK}\n"
        "Synthetic demo data. Every number in this folder was generated by\n"
        "qprobe.paper._demo_payloads() with a fixed seed. None of it is a result.\n",
        encoding="utf-8",
    )
    return demo


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def build_assets(
    *,
    results_dir: Path | str | None = None,
    datasets: Sequence[str] = DATASETS,
    demo: bool = False,
    repo_root: Path | str | None = None,
    paper_assets_dir: Path | str | None = None,
    docs_dir: Path | str | None = None,
    readme_path: Path | str | None = None,
    bundle: bool = True,
    compile_paper: bool = True,
) -> Dict[str, Any]:
    """Build formulas, diagrams, figures, tables, values and the Overleaf bundle.

    The mode comes from the results themselves: ``--demo`` is synthetic,
    otherwise ``run_meta.json`` in the results directory decides between
    ``smoke`` (``paper_assets_smoke/``, watermarked, never touches README) and
    the full run (``paper_assets/``, may update the README results block).
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT

    if demo:
        results_path = Path(results_dir) if results_dir else root / DEMO_DIR_NAME
        mode = "demo"
        write_demo_results(results_path)
    else:
        results_path = Path(results_dir) if results_dir else root / "results"
        mode = results_mode(results_path) or "full"
    smoke = mode == "smoke"

    if demo:
        default_assets = root / DEMO_ASSETS_NAME
    elif smoke:
        default_assets = root / SMOKE_ASSETS_NAME
    else:
        default_assets = root / "paper_assets"
    assets = Path(paper_assets_dir) if paper_assets_dir else default_assets

    # Only a full run may publish into the README results block.
    readme_target = None
    if not demo and not smoke:
        readme_target = Path(readme_path) if readme_path else root / "README.md"

    if not demo:
        missing = values_mod.missing_result_files(results_path, datasets)
        if missing:
            raise FileNotFoundError(
                "Results are incomplete; refusing to build paper assets from nothing.\n"
                "Missing files:\n  " + "\n  ".join(missing) + "\n"
                "Run the pipeline first, or use --demo for synthetic assets."
            )

    docs = Path(docs_dir) if docs_dir else root / "docs"
    assets.mkdir(parents=True, exist_ok=True)
    outputs = AssetOutputs(root=assets)
    watermark = DEMO_WATERMARK if demo else (SMOKE_WATERMARK if smoke else None)
    outputs.add("mode", mode)
    outputs.add("watermark", watermark)

    # 1. formulas (single LaTeX source) + markdown mirror
    if demo:
        header = DEMO_WATERMARK
    elif smoke:
        header = "SMOKE RUN -- NOT FINAL RESULTS"
    else:
        header = ""
    formulas_paths = formulas.write_formulas(assets, docs, header=header)
    outputs.add("formulas", formulas_paths["tex"])
    outputs.add("formulas_markdown", formulas_paths["markdown"])

    # 2. diagrams (data-free, byte-identical on rerun)
    diagram_paths = diagrams.write_diagrams(docs, assets)
    outputs.add("diagrams", {name: [str(p) for p in paths] for name, paths in diagram_paths.items()})

    # 3. tables
    payloads = _metric_payloads(results_path, datasets)
    table_paths = _write_tables(payloads, assets / "tables", demo=demo, smoke=smoke)
    cost_path = _write_cost_table(
        results_path, assets / "tables", datasets, demo=demo, smoke=smoke
    )
    if cost_path is not None:
        table_paths["cost_tex"] = cost_path
    outputs.add("tables", {key: str(value) for key, value in table_paths.items()})

    # 4. figures
    figure_paths = _render_real_figures(
        results_path, assets / "figures", datasets, demo=demo, smoke=smoke
    )
    outputs.add("figures", [str(p) for p in figure_paths])

    # 5. values (+ README block in full runs only)
    values = values_mod.collect_from_results(results_path)
    values_paths = values_mod.write_values(
        values,
        assets,
        demo=demo,
        smoke=smoke,
        readme_path=readme_target,
    )
    outputs.add("values", {key: str(value) for key, value in values_paths.items()})

    # 6. ONE self-contained bundle: main.tex + references.bib + formulas.tex +
    #    values.tex + figures/ + diagrams/ + tables/, all relative to its root.
    _write_references_bib(assets, root)
    main_tex = _write_main_tex(assets)
    outputs.add("main_tex", str(main_tex))
    _write_bundle_readme(assets, demo=demo, smoke=smoke)
    if bundle:
        outputs.add("zip", str(_zip_dir(assets, assets.parent / f"{assets.name}.zip")))

    if compile_paper:
        outputs.add("compile", _compile_if_available(assets))
    else:
        outputs.add("compile", {"status": "skipped", "reason": "compile disabled (--no-compile)"})

    return outputs.to_dict()


def load_values(paper_assets_dir: Path | str) -> Dict[str, Any]:
    """Read ``values.json`` from an assets directory."""
    path = Path(paper_assets_dir) / "values.json"
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
