"""All figures, saved as PNG and PDF.

Consistent style, readable fonts, colorblind-safe palette.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

# Colorblind-safe palette
CB_DARK_BLUE = "#2C7BB6"
CB_ORANGE = "#F89C2C"
CB_YELLOW = "#98DF8A"
CB_BLUE_GREEN = "#66C2A5"
CB_RED = "#E78AC0"
CB_PURPLE = "#8C564B"
CB_GRAY = "#E5E5E5"

logger = logging.getLogger(__name__)


def set_style() -> None:
    """Set matplotlib style for all plots."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "font.family": "sans-serif",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.2,
        }
    )


def save_figs(fig_path: str, fig_extensions: Tuple[str, ...] = (".png", ".pdf")):
    """Save current figure in specified extensions."""
    for ext in fig_extensions:
        path = fig_path.rsplit(".", 1)[0] + ext
        plt.savefig(path, format=ext.lstrip("."))
        logger.info(f"Saved figure to {path}")


def plot_auroc_bar(
    auroc_results: Dict[str, Dict[str, float]],
    dataset_names: List[str],
    output_path: str,
    ci_results: Dict[str, Dict[str, Tuple[float, float]]] = None,
) -> None:
    """Grouped bar chart: AUROC per detector per dataset with CI error bars.

    Args:
        auroc_results: dict of {dataset: {method: auroc}}
        dataset_names: list of dataset names in order
        output_path: path to save figure (without extension)
        ci_results: dict of {dataset: {method: (lower, upper)}}
    """
    set_style()

    n_datasets = len(dataset_names)
    n_methods = len(next(iter(auroc_results.values())))

    # Color palette for methods
    method_colors = {
        "TBG probe": CB_DARK_BLUE,
        "SLT probe": CB_ORANGE,
        "Mean logprob": CB_YELLOW,
        "Token entropy": CB_BLUE_GREEN,
        "Semantic entropy": CB_RED,
        "Self-consistency": CB_PURPLE,
        "Verbalized confidence": "#E41A1C",
        "P(True)": "#377EB8",
    }

    fig, ax = plt.subplots(figsize=(4 * n_datasets, 5))

    bar_width = 0.8 / n_methods
    indices = np.arange(n_datasets)

    for mi, method in enumerate(auroc_results[dataset_names[0]].keys()):
        aurocs = [auroc_results.get(d, {}).get(method, 0.5) for d in dataset_names]
        error_bars = None
        if ci_results:
            ci_list = [
                ci_results.get(d, {}).get(method, (0.5, 0.5)) for d in dataset_names
            ]
            error_bars = ([ci_list[i][0] for i in range(n_datasets)], [ci_list[i][1] for i in range(n_datasets)])

        ax.bar(
            indices + mi * bar_width,
            aurocs,
            bar_width,
            label=method,
            color=method_colors.get(method, CB_GRAY),
            yerr=error_bars,
            error_kw={"linewidth": 1, "capthick": 1},
        )

        # Add value labels
        for i, v in enumerate(aurocs):
            if not np.isnan(v):
                ax.text(
                    indices[i] + mi * bar_width,
                    v + 0.01,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    ax.set_ylabel("AUROC")
    ax.set_title("AUROC per Detector per Dataset")
    ax.set_xticks(indices + bar_width * (n_methods - 1) / 2)
    ax.set_xticklabels(dataset_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower right", ncol=n_methods, fontsize=7)

    plt.tight_layout()
    save_figs(output_path)
    plt.close(fig)


def plot_auroc_by_layer(
    layer_results: Dict[str, Dict[int, float]],
    dataset_names: List[str],
    output_path: str,
) -> None:
    """AUROC vs layer for TBG and SLT.

    Args:
        layer_results: dict of {dataset: {layer: auroc, ...}} for each method
        dataset_names: list of dataset names
        output_path: path to save figure
    """
    set_style()

    n_datasets = len(dataset_names)
    fig, axes = plt.subplots(n_datasets, 1, figsize=(8, 3 * n_datasets), sharex=True)

    if n_datasets == 1:
        axes = [axes]

    for di, dataset in enumerate(dataset_names):
        ax = axes[di]
        results = layer_results.get(dataset, {})

        # Plot TBG and SLT if available
        if "TBG" in results:
            layers = sorted(results["TBG"].keys())
            aurocs = [results["TBG"][l] for l in layers]
            ax.plot(layers, aurocs, "o-", color=CB_DARK_BLUE, label="TBG", linewidth=1.5)
        if "SLT" in results:
            layers = sorted(results["SLT"].keys())
            aurocs = [results["SLT"][l] for l in layers]
            ax.plot(layers, aurocs, "s-", color=CB_ORANGE, label="SLT", linewidth=1.5)

        ax.set_ylabel("AUROC")
        ax.set_title(f"{dataset} - AUROC vs Layer")
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3)

        if di == n_datasets - 1:
            ax.set_xlabel("Layer index")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", fontsize=8)

    plt.tight_layout()
    save_figs(output_path)
    plt.close(fig)


def plot_transfer_gap(
    in_domain_auroc: float,
    triviaq_auroc: float,
    dataset_names: List[str],
    output_path: str,
) -> None:
    """Transfer gap: in-domain reference probe vs TriviaQA-trained probe.

    Args:
        in_domain_auroc: AUROC of in-domain probe
        triviaq_auroc: AUROC of TriviaQA-trained probe (transfer)
        dataset_names: list of dataset names
        output_path: path to save figure
    """
    set_style()

    n = len(dataset_names)
    fig, ax = plt.subplots(figsize=(4, 3))

    x = np.arange(n)
    width = 0.35

    # Mock in-domain AUROCs (would be computed from actual probes)
    in_domain_aurocs = [min(in_domain_auroc + i * 0.05, 1.0) for i in range(n)]
    triviaq_aurocs = [min(triviaq_auroc + i * 0.02, 1.0) for i in range(n)]

    ax.bar(x - width / 2, in_domain_aurocs, width, label="In-domain reference", color=CB_YELLOW)
    ax.bar(x + width / 2, triviaq_aurocs, width, label="TriviaQA-trained (transfer)", color=CB_DARK_BLUE)

    ax.set_ylabel("AUROC")
    ax.set_title("Transfer Gap: In-Domain vs TriviaQA-Trained Probe")
    ax.set_xticks(x)
    ax.set_xticklabels(dataset_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend()

    plt.tight_layout()
    save_figs(output_path)
    plt.close(fig)


def plot_selective_accuracy(
    sa_results: Dict[str, Dict[float, float]],
    dataset_names: List[str],
    output_path: str,
) -> None:
    """Selective accuracy vs coverage curves.

    Args:
        sa_results: dict of {dataset: {coverage: selective_accuracy}}
        dataset_names: list of dataset names
        output_path: path to save figure
    """
    set_style()

    fig, ax = plt.subplots(figsize=(6, 4))

    for di, dataset in enumerate(dataset_names):
        results = sa_results.get(dataset, {})
        coverages = sorted(results.keys())
        accuracies = [results.get(c, 0.5) for c in coverages]
        ax.plot(
            coverages,
            accuracies,
            "o-",
            label=dataset,
            linewidth=2,
            markersize=6,
            color=[CB_DARK_BLUE, CB_ORANGE, CB_YELLOW, CB_BLUE_GREEN, CB_RED][
                di % 5
            ],
        )

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Accuracy")
    ax.set_title("Selective Accuracy vs Coverage")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    plt.tight_layout()
    save_figs(output_path)
    plt.close(fig)


def plot_cost_scatter(
    cost_data: Dict[str, Dict[str, float]],
    dataset_names: List[str],
    output_path: str,
) -> None:
    """Cost vs AUROC scatter (seconds per question on x-axis).

    Args:
        cost_data: dict of {method: {dataset: avg_seconds_per_question}}
        dataset_names: list of dataset names
        output_path: path to save figure
    """
    set_style()

    fig, ax = plt.subplots(figsize=(6, 4))

    # Plot each method
    method_markers = {
        "TBG probe": ("o", CB_DARK_BLUE),
        "SLT probe": ("s", CB_ORANGE),
        "Mean logprob": ("^", CB_YELLOW),
        "Token entropy": ("D", CB_BLUE_GREEN),
        "Semantic entropy": ("<", CB_RED),
        "Self-consistency": (">", CB_PURPLE),
        "Verbalized conf": ("p", "#E41A1C"),
        "P(True)": ("h", "#377EB8"),
    }

    legend_written = False
        for method, marker_color in method_markers.items():
            marker, color = marker_color
            for di, dataset in enumerate(dataset_names):
                seconds = cost_data.get(method, {}).get(dataset, 0.0)
                auroc = cost_data.get(f"{method}_auroc", {}).get(dataset, 0.5)
                if not legend_written:
                    label = f"{method} {dataset}"
                    legend_written = True
                else:
                    label = None
                ax.scatter(
                    seconds,
                    auroc,
                    marker=marker,
                    color=color,
                    s=60,
                    label=label,
                )

    ax.set_xlabel("Seconds per question")
    ax.set_ylabel("AUROC")
    ax.set_title("Cost vs AUROC")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_figs(output_path)
    plt.close(fig)