"""Paper figures, built only from measured results.

Every function takes already-computed numbers (dicts loaded from
``results/``); nothing is simulated. Figures are written as 300 dpi PNG and as
PDF, with fixed metadata so a rerun on identical data gives identical files.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # non-interactive backend (must precede pyplot import)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

logger = logging.getLogger(__name__)

# Colour-blind-safe palette (Okabe-Ito derived).
COLORS = {
    "tbg_probe": "#0072B2",
    "slt_probe": "#D55E00",
    "mean_logprob": "#E69F00",
    "token_entropy": "#009E73",
    "semantic_entropy": "#CC79A7",
    "self_consistency": "#56B4E9",
    "verbalized_confidence": "#8C564B",
    "ptrue": "#7F7F7F",
}

LABELS = {
    "tbg_probe": "TBG probe (question-only)",
    "slt_probe": "SLT probe",
    "mean_logprob": "Mean log-prob",
    "token_entropy": "Token entropy",
    "semantic_entropy": "Semantic entropy",
    "self_consistency": "Self-consistency",
    "verbalized_confidence": "Verbalized confidence",
    "ptrue": "P(True)",
}

DATASET_LABELS = {
    "triviaqa": "TriviaQA",
    "hotpotqa": "HotpotQA",
    "twikimultihop": "2WikiMultiHopQA",
    "musique": "MuSiQue-Ans",
}

FIG_DPI = 300


def set_style() -> None:
    """Deterministic, publication-friendly matplotlib style."""
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 7,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "font.family": "sans-serif",
            "figure.dpi": 100,
            "savefig.dpi": FIG_DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "svg.hashsalt": "qprobe",
        }
    )


def _metadata(fmt: str) -> Dict[str, Any]:
    """Fixed metadata so reruns on identical data are byte-identical."""
    if fmt == "pdf":
        return {"Creator": "qprobe", "Producer": "qprobe", "CreationDate": None, "ModDate": None}
    if fmt == "svg":
        return {"Creator": "qprobe", "Date": None}
    return {"Software": "qprobe"}


def save_figure(
    fig: Any,
    path_stem: Path | str,
    *,
    formats: Sequence[str] = ("png", "pdf"),
    watermark: Optional[str] = None,
    dpi: int = FIG_DPI,
) -> List[Path]:
    """Save ``fig`` to ``<stem>.png/.pdf`` (plus any requested format)."""
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    if watermark:
        fig.text(
            0.5,
            0.5,
            watermark,
            ha="center",
            va="center",
            rotation=30,
            fontsize=28,
            color="red",
            alpha=0.25,
        )
    written: List[Path] = []
    for fmt in formats:
        out = stem.with_suffix(f".{fmt}")
        fig.savefig(out, format=fmt, dpi=dpi, metadata=_metadata(fmt))
        written.append(out)
        logger.info("Saved %s", out)
    plt.close(fig)
    return written


def _require(data: Mapping[str, Any], what: str) -> None:
    if not data:
        raise ValueError(f"No data for {what}; refusing to draw an empty/fabricated figure")


def plot_auroc_bars(
    results: Mapping[str, Mapping[str, Mapping[str, float]]],
    path_stem: Path | str,
    *,
    datasets: Optional[Sequence[str]] = None,
    methods: Optional[Sequence[str]] = None,
    chance_line: float = 0.5,
    formats: Sequence[str] = ("png", "pdf"),
    watermark: Optional[str] = None,
) -> List[Path]:
    """Grouped bars: ``results[dataset][method] = {auroc, ci_lower, ci_upper}``."""
    _require(results, "AUROC bars")
    dataset_list = list(datasets) if datasets else sorted(results)
    method_list = (
        list(methods) if methods else sorted({m for d in results.values() for m in d})
    )
    set_style()
    fig, ax = plt.subplots(figsize=(1.15 * len(dataset_list) + 2.2, 3.2))
    n_methods = len(method_list)
    width = 0.8 / n_methods
    positions = np.arange(len(dataset_list))

    for mi, method in enumerate(method_list):
        values, lower_err, upper_err = [], [], []
        for dataset in dataset_list:
            record = results.get(dataset, {}).get(method, {})
            value = record.get("auroc", np.nan)
            values.append(value)
            lo = record.get("ci_lower", value)
            hi = record.get("ci_upper", value)
            lower_err.append(max(0.0, value - lo) if np.isfinite(value) else 0.0)
            upper_err.append(max(0.0, hi - value) if np.isfinite(value) else 0.0)
        ax.bar(
            positions + mi * width,
            values,
            width,
            yerr=[lower_err, upper_err],
            label=LABELS.get(method, method),
            color=COLORS.get(method, "#999999"),
            error_kw={"linewidth": 0.8, "capsize": 1.5},
        )

    ax.axhline(chance_line, color="#444444", linestyle="--", linewidth=0.8)
    ax.set_ylabel("AUROC (higher = detector is better)")
    ax.set_xticks(positions + width * (n_methods - 1) / 2)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in dataset_list])
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    return save_figure(fig, path_stem, formats=formats, watermark=watermark)


def plot_auroc_by_layer(
    curves: Mapping[str, Mapping[str, Mapping[int, float]]],
    path_stem: Path | str,
    *,
    formats: Sequence[str] = ("png", "pdf"),
    watermark: Optional[str] = None,
) -> List[Path]:
    """``curves[dataset][method] = {layer: validation AUROC}``."""
    _require(curves, "AUROC vs layer")
    dataset_list = sorted(curves)
    set_style()
    fig, axes = plt.subplots(
        1, len(dataset_list), figsize=(3.0 * len(dataset_list), 2.6), squeeze=False
    )
    for column, dataset in enumerate(dataset_list):
        ax = axes[0][column]
        for method, curve in sorted(curves[dataset].items()):
            layers = sorted(int(layer) for layer in curve)
            if not layers:
                continue
            ax.plot(
                layers,
                [curve[layer] for layer in layers],
                marker="o" if method == "tbg_probe" else "s",
                markersize=3,
                linewidth=1.2,
                color=COLORS.get(method, "#999999"),
                label=LABELS.get(method, method),
            )
        ax.axhline(0.5, color="#444444", linestyle="--", linewidth=0.7)
        ax.set_title(DATASET_LABELS.get(dataset, dataset))
        ax.set_xlabel("Layer")
        if column == 0:
            ax.set_ylabel("AUROC")
        ax.set_ylim(0.4, 1.0)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    return save_figure(fig, path_stem, formats=formats, watermark=watermark)


def plot_transfer_gap(
    rows: Sequence[Mapping[str, Any]],
    path_stem: Path | str,
    *,
    formats: Sequence[str] = ("png", "pdf"),
    watermark: Optional[str] = None,
) -> List[Path]:
    """``rows``: dicts with dataset, in_domain_auroc, transfer_auroc, gap."""
    _require(list(rows), "transfer gap")
    set_style()
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    labels = [DATASET_LABELS.get(row["dataset"], row["dataset"]) for row in rows]
    positions = np.arange(len(rows))
    in_domain = [row["in_domain_auroc"] for row in rows]
    transfer = [row["transfer_auroc"] for row in rows]
    width = 0.36
    ax.bar(positions - width / 2, in_domain, width, label="In-domain probe", color="#009E73")
    ax.bar(
        positions + width / 2,
        transfer,
        width,
        label="TriviaQA-trained (transfer)",
        color=COLORS["tbg_probe"],
    )
    for position, row in zip(positions, rows, strict=True):
        gap = row["gap"]
        ax.annotate(
            f"{gap:+.3f}",
            xy=(position, max(row["in_domain_auroc"], row["transfer_auroc"]) + 0.012),
            ha="center",
            fontsize=7,
        )
    ax.axhline(0.5, color="#444444", linestyle="--", linewidth=0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.4, 1.0)
    ax.legend(frameon=False, loc="lower right")
    return save_figure(fig, path_stem, formats=formats, watermark=watermark)


def plot_hops_auroc(
    hops_results: Mapping[str, Mapping[int, float]],
    path_stem: Path | str,
    *,
    formats: Sequence[str] = ("png", "pdf"),
    watermark: Optional[str] = None,
) -> List[Path]:
    """``hops_results[method] = {hop_count: auroc}`` (MuSiQue only)."""
    _require(hops_results, "AUROC by hop count")
    set_style()
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for method, raw_curve in sorted(hops_results.items()):
        curve = {int(hop): value for hop, value in raw_curve.items()}
        hops = sorted(curve)
        ax.plot(
            hops,
            [curve[hop] for hop in hops],
            marker="o",
            color=COLORS.get(method, "#999999"),
            label=LABELS.get(method, method),
        )
    ax.axhline(0.5, color="#444444", linestyle="--", linewidth=0.7)
    ax.set_xlabel("MuSiQue hops")
    ax.set_ylabel("AUROC")
    ax.set_xticks(sorted({int(h) for curve in hops_results.values() for h in curve}))
    ax.set_ylim(0.4, 1.0)
    ax.legend(frameon=False)
    return save_figure(fig, path_stem, formats=formats, watermark=watermark)


def plot_selective_accuracy(
    curves: Mapping[str, Mapping[str, Mapping[float, float]]],
    path_stem: Path | str,
    *,
    methods: Optional[Sequence[str]] = None,
    formats: Sequence[str] = ("png", "pdf"),
    watermark: Optional[str] = None,
) -> List[Path]:
    """``curves[dataset][method] = {coverage: selective accuracy}``."""
    _require(curves, "selective accuracy")
    set_style()
    datasets = sorted(curves)
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.0 * len(datasets), 2.6), squeeze=False)
    method_list = (
        list(methods)
        if methods
        else sorted({m for d in curves.values() for m in d})
    )
    for column, dataset in enumerate(datasets):
        ax = axes[0][column]
        for method in method_list:
            curve = curves[dataset].get(method, {})
            if not curve:
                continue
            coverages = sorted(float(c) for c in curve)
            ax.plot(
                coverages,
                [curve[c] for c in coverages],
                marker="o",
                markersize=3,
                color=COLORS.get(method, "#999999"),
                label=LABELS.get(method, method),
            )
        ax.set_title(DATASET_LABELS.get(dataset, dataset))
        ax.set_xlabel("Coverage")
        if column == 0:
            ax.set_ylabel("Selective accuracy")
        ax.set_ylim(0.0, 1.0)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), frameon=False)
    return save_figure(fig, path_stem, formats=formats, watermark=watermark)


def plot_cost_vs_auroc(
    rows: Sequence[Mapping[str, Any]],
    path_stem: Path | str,
    *,
    formats: Sequence[str] = ("png", "pdf"),
    watermark: Optional[str] = None,
) -> List[Path]:
    """``rows``: dicts with method, dataset, seconds_per_question, auroc."""
    _require(list(rows), "cost vs AUROC")
    set_style()
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for method in sorted({row["method"] for row in rows}):
        subset = [row for row in rows if row["method"] == method]
        ax.scatter(
            [row["seconds_per_question"] for row in subset],
            [row["auroc"] for row in subset],
            s=36,
            color=COLORS.get(method, "#999999"),
            label=LABELS.get(method, method),
            marker="o",
        )
        for row in subset:
            ax.annotate(
                DATASET_LABELS.get(row["dataset"], row["dataset"])[:3],
                xy=(row["seconds_per_question"], row["auroc"]),
                fontsize=5,
                xytext=(2, 2),
                textcoords="offset points",
            )
    ax.set_xlabel("Seconds per question (measured)")
    ax.set_ylabel("AUROC")
    ax.set_xscale("log")
    ax.axhline(0.5, color="#444444", linestyle="--", linewidth=0.7)
    ax.legend(frameon=False, fontsize=6)
    return save_figure(fig, path_stem, formats=formats, watermark=watermark)


def plot_reliability(
    reliability: Mapping[str, Mapping[str, Sequence[float]]],
    path_stem: Path | str,
    *,
    formats: Sequence[str] = ("png", "pdf"),
    watermark: Optional[str] = None,
) -> List[Path]:
    """``reliability[dataset] = {"bin_centre", "observed_error_rate", "count"}``."""
    _require(reliability, "reliability diagram")
    set_style()
    datasets = sorted(reliability)
    fig, axes = plt.subplots(1, len(datasets), figsize=(2.8 * len(datasets), 2.6), squeeze=False)
    for column, dataset in enumerate(datasets):
        ax = axes[0][column]
        data = reliability[dataset]
        centres = data["bin_centre"]
        observed = data["observed_error_rate"]
        counts = data["count"]
        keep = [
            i
            for i, (count, observed_value) in enumerate(zip(counts, observed, strict=True))
            if count and np.isfinite(observed_value)
        ]
        ax.plot([0, 1], [0, 1], linestyle="--", color="#444444", linewidth=0.7)
        ax.plot(
            [centres[i] for i in keep],
            [observed[i] for i in keep],
            marker="o",
            markersize=3,
            color=COLORS["tbg_probe"],
        )
        ax.set_title(DATASET_LABELS.get(dataset, dataset))
        ax.set_xlabel("Predicted P(wrong)")
        if column == 0:
            ax.set_ylabel("Observed error rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    return save_figure(fig, path_stem, formats=formats, watermark=watermark)


def plot_dataset_accuracy(
    accuracy: Mapping[str, float],
    n_questions: Mapping[str, int],
    path_stem: Path | str,
    *,
    formats: Sequence[str] = ("png", "pdf"),
    watermark: Optional[str] = None,
) -> List[Path]:
    """How often the greedy answer is correct per dataset (context for AUROC)."""
    _require(dict(accuracy), "dataset accuracy")
    set_style()
    datasets = sorted(accuracy)
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.bar(
        [DATASET_LABELS.get(d, d) for d in datasets],
        [accuracy[d] for d in datasets],
        color="#999999",
    )
    for index, dataset in enumerate(datasets):
        ax.annotate(
            f"n={n_questions.get(dataset, 0)}",
            xy=(index, accuracy[dataset] + 0.015),
            ha="center",
            fontsize=6,
        )
    ax.set_ylabel("Greedy-answer accuracy")
    ax.set_ylim(0, 1)
    return save_figure(fig, path_stem, formats=formats, watermark=watermark)
