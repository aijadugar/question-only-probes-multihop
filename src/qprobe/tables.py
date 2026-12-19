"""Results -> LaTeX / CSV tables (booktabs, no manually typed numbers).

Every cell is formatted from an already-computed result dict. Table notes are
generated too, including an explicit note when a bootstrap CI includes 0.5.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Sequence

logger = logging.getLogger(__name__)

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def tex_escape(text: Any) -> str:
    """Escape a string for LaTeX text mode."""
    return "".join(_LATEX_ESCAPES.get(char, char) for char in str(text))


def fmt_auroc(value: float) -> str:
    """Three decimals, or an em dash for a missing value (never a fabricated 0.5)."""
    if value is None or value != value:  # NaN check without numpy
        return "--"
    return f"{value:.3f}"


def fmt_ci(record: Mapping[str, Any]) -> str:
    """``0.712 [0.681, 0.744]``; ``--`` when the CI is absent."""
    value = record.get("auroc")
    lower = record.get("ci_lower")
    upper = record.get("ci_upper")
    if lower is None or upper is None or lower != lower or upper != upper:
        return fmt_auroc(value)
    return f"{fmt_auroc(value)} [{fmt_auroc(lower)}, {fmt_auroc(upper)}]"


def ci_note(records: Iterable[Mapping[str, Any]], alpha: float = 0.05) -> str:
    """Note text mentioning any CI that includes chance."""
    pct = int(round((1 - alpha) * 100))
    including = [
        str(record.get("label", "?"))
        for record in records
        if record.get("ci_includes_chance") or (
            record.get("ci_lower", 1.0) is not None
            and record.get("ci_upper", 0.0) is not None
            and record.get("ci_lower", 1.0) <= 0.5 <= record.get("ci_upper", 0.0)
        )
    ]
    base = f"95\\% percentile bootstrap CIs over questions ({pct}\\% interval)."
    if including:
        return base + " Ci includes 0.5 for: " + ", ".join(tex_escape(x) for x in including) + "."
    return base + " No CI includes 0.5."


def write_csv(path: Path | str, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> Path:
    """Write rows to CSV with a fixed column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    return path


def write_tex(path: Path | str, text: str) -> Path:
    """Write a LaTeX fragment with a trailing newline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.rstrip("\n") + "\n")
    return path


# --------------------------------------------------------------------------- #
# AUROC table
# --------------------------------------------------------------------------- #


def auroc_table(
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    datasets: Sequence[str],
    methods: Sequence[str],
    labels: Mapping[str, str] | None = None,
    caption: str = "Hallucination detection AUROC per method and test set.",
    label: str = "tab:auroc",
) -> str:
    """``results[dataset][method] = {auroc, ci_lower, ci_upper, ci_includes_chance}``."""
    labels = labels or {}
    rows: List[Mapping[str, Any]] = []
    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "c" * len(datasets) + "}",
        r"\toprule",
        "Method & " + " & ".join(tex_escape(d) for d in datasets) + r" \\",
        r"\midrule",
    ]
    for method in methods:
        cells = []
        for dataset in datasets:
            record = dict(results.get(dataset, {}).get(method, {}))
            record.setdefault("label", f"{method}/{dataset}")
            rows.append(record)
            cells.append(fmt_ci(record))
        lines.append(tex_escape(labels.get(method, method)) + " & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\par\footnotesize\raggedright {ci_note(rows)}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Cost table
# --------------------------------------------------------------------------- #


def cost_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    caption: str = "Measured detection cost per question.",
    label: str = "tab:cost",
    labels: Mapping[str, str] | None = None,
) -> str:
    """Rows from ``costs.cost_table_rows``: forward passes & seconds per question."""
    labels = labels or {}
    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Method & Dataset & Forward passes / q & Measured seconds / q & GPU peak (MiB) \\",
        r"\midrule",
    ]
    for row in rows:
        passes = row.get("forward_passes_per_question")
        seconds = row.get("seconds_per_question")
        peak = row.get("gpu_memory_peak_mb")
        passes_text = "--" if passes is None or passes != passes else f"{passes:.2f}"
        seconds_text = "--" if seconds is None or seconds != seconds else f"{seconds:.3f}"
        peak_text = "--" if peak is None or peak != peak else f"{peak:.0f}"
        lines.append(
            tex_escape(labels.get(row["method"], row["method"]))
            + " & "
            + tex_escape(row["dataset"])
            + f" & {passes_text} & {seconds_text} & {peak_text}"
            + r" \\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\par\footnotesize\raggedright Forward passes and seconds are accumulated by "
        r"\texttt{CostTracker} during the run; the TBG probe uses one prompt forward pass "
        r"and generates no tokens. Missing measurements are shown as --, never as 0; "
        r"GPU peak is the measured peak allocated memory (-- when no GPU was used).",
        r"\end{table}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Transfer gap table
# --------------------------------------------------------------------------- #


def transfer_gap_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    caption: str = "Transfer gap of the TriviaQA-trained TBG probe.",
    label: str = "tab:transfergap",
) -> str:
    """Rows: dataset, in_domain_auroc, transfer_auroc, gap."""
    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Dataset & In-domain AUROC & Transfer AUROC & $\Delta$ \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            tex_escape(row["dataset"])
            + f" & {fmt_auroc(row['in_domain_auroc'])}"
            + f" & {fmt_auroc(row['transfer_auroc'])}"
            + f" & {row['gap']:+.3f}"
            + r" \\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\par\footnotesize\raggedright "
        r"$\Delta_{\mathcal{D}} = \mathrm{AUROC}_{\mathrm{in\text{-}domain}}(\mathcal{D}) "
        r"- \mathrm{AUROC}_{\mathrm{transfer}}(\mathcal{D})$; "
        r"positive means the in-domain probe ranks failures better.",
        r"\end{table}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Dataset summary (accuracy + n) and hop breakdown
# --------------------------------------------------------------------------- #


def dataset_summary_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    caption: str = "Closed-book accuracy of the greedy answer.",
    label: str = "tab:accuracy",
) -> str:
    """Rows: dataset, n_questions, accuracy, n_wrong."""
    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Dataset & $n$ & Accuracy & Wrong \\",
        r"\midrule",
    ]
    for row in rows:
        accuracy = row.get("accuracy")
        accuracy_text = "--" if accuracy is None or accuracy != accuracy else f"{accuracy:.3f}"
        lines.append(
            tex_escape(row["dataset"])
            + f" & {row.get('n_questions', 0)}"
            + f" & {accuracy_text}"
            + f" & {row.get('n_wrong', 0)}"
            + r" \\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def hops_table(
    results: Mapping[str, Mapping[int, float]],
    *,
    caption: str = "AUROC by MuSiQue hop count.",
    label: str = "tab:musiquehops",
    labels: Mapping[str, str] | None = None,
) -> str:
    """``results[method][hop_count] = auroc``."""
    labels = labels or {}
    hops = sorted({int(hop) for curve in results.values() for hop in curve})
    lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "r" * len(hops) + "}",
        r"\toprule",
        "Method & " + " & ".join(f"{hop}-hop" for hop in hops) + r" \\",
        r"\midrule",
    ]
    for method, raw_curve in sorted(results.items()):
        curve = {int(hop): value for hop, value in raw_curve.items()}
        cells = [fmt_auroc(curve.get(hop)) for hop in hops]
        lines.append(tex_escape(labels.get(method, method)) + " & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines)
