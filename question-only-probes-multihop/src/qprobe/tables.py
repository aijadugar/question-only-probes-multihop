"""Results -> pandas -> LaTeX/CSV tables.

Contains cost table, breakdown tables, and aggregate summary tables.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)


def format_auroc_with_ci(
    auroc: float, lower: float, upper: float
) -> str:
    """Format AUROC with bootstrap CI."""
    return f"{auroc:.3f} ({lower:.3f}-{upper:.3f})"


def format_table_auroc_by_dataset(
    auroc_results: Dict[str, Dict[str, float]],
    ci_results: Dict[str, Dict[str, Tuple[float, float]]],
    dataset_names: List[str],
    method_names: List[str],
) -> str:
    """Generate LaTeX table: AUROC per detector per dataset with CI.

    Returns LaTeX string.
    """
    n_datasets = len(dataset_names)
    n_methods = len(method_names)

    # Build table data
    data = []
    for method in method_names:
        row = [method]
        for dataset in dataset_names:
            auroc = auroc_results.get(dataset, {}).get(method, 0.5)
            ci = ci_results.get(dataset, {}).get(method, (0.5, 0.5))
            row.append(format_auroc_with_ci(auroc, ci[0], ci[1]))
        data.append(row)

    # LaTeX table
    col_spec = "l" + "c" * n_datasets
    lines = []
    lines.append(r"\begin{table}[!ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{AUROC per detector per dataset with 95\% bootstrap CIs}")
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    # Header
    header = ["Method"] + dataset_names
    lines.append(" & ".join(header) + r" \\")
    lines.append(r"\midrule")

    # Data rows
    for row in data:
        lines.append(" & ".join(row) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def format_cost_table(
    cost_trackers: Dict[str, object],  # CostTracker objects
    dataset_names: List[str],
) -> str:
    """Generate LaTeX cost table: forward passes, seconds/question per method per dataset.

    Returns LaTeX string.
    """
    # Build data
    method_names = list(cost_trackers.keys())
    n_methods = len(method_names)
    n_datasets = len(dataset_names)

    # Table header
    lines = []
    lines.append(r"\begin{table}[!ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{Forward-pass costs and wall-clock time per method per dataset}")
    lines.append(r"\begin{tabular}{l" + "c" * n_datasets + "c}")
    lines.append(r"\toprule")
    # Method + datasets + avg
    header = ["Method"] + [f"{d}" for d in dataset_names] + ["Avg"]
    lines.append(" & ".join(header) + r" \\")
    lines.append(r"\midrule")

    # Compute average seconds across datasets for each method
    for method in method_names:
        row = [method]
        total_seconds = 0.0
        for dataset in dataset_names:
            avg_sec = cost_trackers[method].per_question.get(dataset, [0.0])
            if isinstance(avg_sec, list) and len(avg_sec) > 0:
                sec_val = float(np.mean(avg_sec))
            else:
                sec_val = 0.0
            total_seconds += sec_val
            row.append(f"{sec_val:.2f}")
        avg_overall = total_seconds / n_datasets if n_datasets > 0 else 0.0
        row.append(f"{avg_overall:.2f}")
        lines.append(" & ".join(row) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def format_breakdown_table(
    results: Dict[str, Dict],
    dataset_names: List[str],
    qtype_names: List[str] = None,
) -> str:
    """Generate breakdown table by dataset, with MuSiQue by hops sub-table.

    Returns LaTeX string.
    """
    lines = []
    lines.append(r"\begin{table}[!ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{Per-dataset results}")
    lines.append(r"\begin{tabular}{lcc}")
    lines.append(r"\toprule")
    lines.append(r"Dataset & AUROC & N questions \\")
    lines.append(r"\midrule")

    for dataset in dataset_names:
        r = results.get(dataset, {})
        auroc = r.get("auroc", 0.5)
        n_questions = r.get("n_questions", 0)
        lines.append(f"{dataset} & {auroc:.3f} & {n_questions} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)
