"""Single source of truth for every formula in the paper.

Each :class:`Formula` carries its LaTeX and a small **independent** reference
implementation (pure numpy, written from the definition, not by calling the
library). ``tests/test_formulas.py`` checks that the library's own
implementation reproduces the reference on toy inputs, so the equation in the
paper and the code that produced the numbers cannot drift apart.

``write_formulas(...)`` emits:

* ``paper_assets/formulas.tex`` -- ``equation`` environments with ``\\label{eq:...}``
* ``docs/formulas.md``         -- the same equations as ``$$`` blocks
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _sigmoid(value):
    return 1.0 / (1.0 + np.exp(-np.asarray(value, dtype=float)))


# --------------------------------------------------------------------------- #
# Independent reference implementations (the "check" side of every test)
# --------------------------------------------------------------------------- #


def ref_mean_logprob(token_logprobs: Sequence[float]) -> float:
    arr = np.asarray(token_logprobs, dtype=float)
    if arr.size == 0:
        return float("nan")
    return float(arr.sum() / arr.size)


def ref_mean_token_entropy(logits_matrix: np.ndarray) -> float:
    logits = np.asarray(logits_matrix, dtype=float)
    probs = _softmax(logits)
    entropies = -np.sum(probs * np.log(probs), axis=-1)
    return float(np.mean(entropies))


def ref_semantic_entropy(cluster_labels: Sequence[int]) -> float:
    labels = np.asarray(cluster_labels, dtype=int)
    n = labels.size
    total = 0.0
    for cluster in np.unique(labels):
        p = float(np.sum(labels == cluster)) / n
        total -= p * math.log(p)
    return total


def ref_self_consistency(labels_with_greedy: Sequence[int]) -> float:
    labels = np.asarray(labels_with_greedy, dtype=int)
    greedy, samples = labels[0], labels[1:]
    return float(np.sum(samples == greedy) / samples.size)


def ref_ptrue(pt_logit: float, pf_logit: float) -> float:
    probs = _softmax(np.asarray([pt_logit, pf_logit], dtype=float))
    return float(probs[0])


def ref_logistic_objective(
    w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, C: float
) -> float:
    margins = (np.asarray(X, dtype=float) @ np.asarray(w, dtype=float)) + b
    losses = np.logaddexp(0.0, -np.asarray(y, dtype=float) * margins)
    return float(0.5 * np.sum(w * w) + C * np.sum(losses))


def ref_probe_probability(w: Sequence[float], z: Sequence[float], b: float) -> float:
    return float(_sigmoid(np.dot(np.asarray(w, dtype=float), np.asarray(z, dtype=float)) + b))


def ref_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Brute-force pairwise AUROC with 0.5 credit for ties."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        raise ValueError("AUROC needs both classes")
    wins = 0.0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(wins / (pos.size * neg.size))


def ref_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & ((p < hi) if b < n_bins - 1 else (p <= hi))
        count = int(np.sum(mask))
        if count == 0:
            continue
        total += (count / p.size) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(total)


def ref_brier(probs: Sequence[float], labels: Sequence[int]) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    return float(np.mean((p - y) ** 2))


def ref_platt(scores: Sequence[float], a: float, b: float) -> np.ndarray:
    return _sigmoid(a * np.asarray(scores, dtype=float) + b)


def ref_risk_coverage(scores: Sequence[float], labels: Sequence[int]) -> tuple:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    order = np.argsort(s, kind="mergesort")
    sorted_y = y[order]
    coverages = np.arange(1, s.size + 1) / s.size
    risks = np.cumsum(sorted_y) / np.arange(1, s.size + 1)
    return coverages, risks


def ref_aurac(scores: Sequence[float], labels: Sequence[int], n_points: int = 200) -> float:
    """Trapezoidal integral of the risk-coverage curve on a dense coverage grid."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    order = np.argsort(s, kind="mergesort")
    cumulative_risk = np.cumsum(y[order]) / np.arange(1, y.size + 1)
    coverages = np.linspace(0.0, 1.0, n_points + 1)
    k = np.clip(np.ceil(coverages * y.size).astype(int), 1, y.size)
    risks = cumulative_risk[k - 1]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(risks, coverages))


def ref_selective_accuracy(scores: Sequence[float], labels: Sequence[int], coverage: float) -> float:
    _, risks = ref_risk_coverage(scores, labels)
    index = int(round(coverage * len(risks))) - 1
    index = min(max(index, 0), len(risks) - 1)
    return float(1.0 - risks[index])


def ref_transfer_gap(in_domain_auroc: float, transfer_auroc: float) -> float:
    return float(in_domain_auroc - transfer_auroc)


# --------------------------------------------------------------------------- #
# Formula registry
# --------------------------------------------------------------------------- #


def _split(*lines: str, indent: str = "  ") -> str:
    """Wrap aligned equation lines in amsmath ``split``.

    ``split`` (not bare ``\\qquad``) is what keeps the wide equations inside the
    text block: every physical row is short, so no formula overflows the margin.
    The result is valid both inside ``equation`` in LaTeX and inside ``$$`` in
    the markdown mirror.
    """
    rows = (" \\\\\n" + indent).join(lines)
    return "\\begin{split}\n" + indent + rows + "\n\\end{split}"


@dataclass(frozen=True)
class Formula:
    """One paper equation and its independent numpy reference."""

    key: str
    title: str
    latex: str
    description: str
    reference: Callable[..., object]


FORMULAS: Dict[str, Formula] = {
    "meanlogprob": Formula(
        key="eq:meanlogprob",
        title="Mean token log-probability",
        latex=(
            r"\operatorname{MLP}(x) = \frac{1}{T}\sum_{t=1}^{T}\log p_t(y_t)"
        ),
        description=(
            "Mean log-probability of the greedy answer's T tokens; the error score is its "
            "negation, so more negative likelihood means higher (worse) error."
        ),
        reference=ref_mean_logprob,
    ),
    "tokenentropy": Formula(
        key="eq:tokenentropy",
        title="Mean token entropy",
        latex=_split(
            r"\bar{H}(x) &= \frac{1}{T}\sum_{t=1}^{T}H_t, ",
            r"H_t &= -\sum_{v\in\mathcal{V}}p_t(v)\log p_t(v)",
        ),
        description=(
            "Entropy of the next-token distribution at each answer position, averaged over "
            "the answer; already oriented as an error score."
        ),
        reference=ref_mean_token_entropy,
    ),
    "semanticentropy": Formula(
        key="eq:semanticentropy",
        title="Discrete semantic entropy",
        latex=_split(
            r"H_{\mathrm{SE}}(x) &= -\sum_{k=1}^{K}p(C_k\mid x)\log p(C_k\mid x), ",
            r"p(C_k\mid x) &= \frac{1}{N}\sum_{j=1}^{N}\mathbf{1}\!\left[s_j\in C_k\right]",
        ),
        description=(
            "Entropy of the cluster-size distribution over N sampled answers, with clusters "
            "formed by bidirectional entailment."
        ),
        reference=ref_semantic_entropy,
    ),
    "selfconsistency": Formula(
        key="eq:selfconsistency",
        title="Self-consistency",
        latex=_split(
            r"\mathrm{SC}(x) &= \frac{1}{N}\sum_{j=1}^{N}"
            r"\mathbf{1}\!\left[s_j\in C(a_{\mathrm{greedy}})\right], ",
            r"E_{\mathrm{SC}}(x) &= 1-\mathrm{SC}(x)",
        ),
        description=(
            "Fraction of the N samples clustered with the greedy answer; the error score is "
            "one minus that fraction."
        ),
        reference=ref_self_consistency,
    ),
    "ptrue": Formula(
        key="eq:ptrue",
        title="P(True)",
        latex=_split(
            r"P(\mathrm{True}\mid x) &= \frac{p_T}{p_T+p_F}, ",
            r"E_{\mathrm{PTrue}}(x) &= 1-P(\mathrm{True}\mid x)",
        ),
        description=(
            "Normalized next-token probability of True over True+False after the P(True) "
            "prompt; the error score is one minus it."
        ),
        reference=ref_ptrue,
    ),
    "probe": Formula(
        key="eq:probe",
        title="Question-only (TBG) probe",
        latex=_split(
            r"p(\mathrm{wrong}\mid x) &= \sigma\!\left(w^{\top}z+b\right), ",
            r"z &= \frac{h_{\mathrm{TBG}}^{(\ell)}-\mu_{\mathrm{train}}}"
            r"{\mathrm{sd}_{\mathrm{train}}}",
        ),
        description=(
            "Linear probe on the layer-l hidden state at the last prompt token (TBG), "
            "standardized with train-split statistics only."
        ),
        reference=ref_probe_probability,
    ),
    "probeobjective": Formula(
        key="eq:probeobjective",
        title="Probe training objective",
        latex=_split(
            r"\min_{w,b}\; &\frac{1}{2}\lVert w\rVert_2^2 ",
            r"&+ C\sum_{i=1}^{n}\log\!\left(1+\exp\!\left(-y_i"
            r"\left(w^{\top}z_i+b\right)\right)\right)",
        ),
        description=(
            "L2-regularized logistic loss as scikit-learn defines it; the penalty strength "
            "lambda in the paper's wording is 1/C."
        ),
        reference=ref_logistic_objective,
    ),
    "auroc": Formula(
        key="eq:auroc",
        title="AUROC of an error score",
        latex=_split(
            r"\mathrm{AUROC} &= \Pr\!\left(s_{\mathrm{wrong}} > s_{\mathrm{right}}\right) ",
            r"&\quad + \tfrac{1}{2}\Pr\!\left(s_{\mathrm{wrong}} = s_{\mathrm{right}}\right)",
        ),
        description=(
            "Probability that a wrong answer scores above a correct one, with half credit "
            "for ties."
        ),
        reference=ref_auroc,
    ),
    "ece": Formula(
        key="eq:ece",
        title="Expected calibration error",
        latex=_split(
            r"\mathrm{ECE} &= \sum_{b=1}^{B}\frac{\lvert B_b\rvert}{n} ",
            r"&\quad \cdot \left\lvert\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right\rvert",
        ),
        description=(
            "Bin-weighted gap between observed error rate and mean predicted P(wrong) over "
            "B equal-width bins of [0, 1]."
        ),
        reference=ref_ece,
    ),
    "brier": Formula(
        key="eq:brier",
        title="Brier score",
        latex=(
            r"\mathrm{BS} = \frac{1}{n}\sum_{i=1}^{n}\left(p_i-y_i\right)^2"
        ),
        description="Mean squared error between predicted P(wrong) and the wrong-answer label.",
        reference=ref_brier,
    ),
    "platt": Formula(
        key="eq:platt",
        title="Platt scaling",
        latex=(
            r"\hat{p}_i = \sigma\!\left(a\,s_i+b\right)"
        ),
        description=(
            "Two-parameter calibration fitted by maximum likelihood on the TriviaQA "
            "validation split only, then applied unchanged to every test set."
        ),
        reference=ref_platt,
    ),
    "aurac": Formula(
        key="eq:aurac",
        title="Area under the risk-coverage curve",
        latex=_split(
            r"\mathrm{AURAC} &= \int_{0}^{1}r(c)\,\mathrm{d}c, ",
            r"r(c) &= \frac{1}{\lceil cn\rceil}\sum_{i=1}^{\lceil cn\rceil}y_{(i)}",
        ),
        description=(
            "Risk (error rate) among the retained most-confident fraction c, integrated over "
            "coverage; lower is better."
        ),
        reference=ref_aurac,
    ),
    "selectiveaccuracy": Formula(
        key="eq:selectiveaccuracy",
        title="Selective accuracy at coverage c",
        latex=(
            r"\mathrm{Acc}(c) = 1-r(c)"
        ),
        description=(
            "Accuracy on the fraction c of questions the detector believes are most likely "
            "correct (lowest error score)."
        ),
        reference=ref_selective_accuracy,
    ),
    "transfergap": Formula(
        key="eq:transfergap",
        title="Transfer gap",
        latex=_split(
            r"\Delta_{\mathcal{D}} &= \mathrm{AUROC}_{\mathrm{in\text{-}domain}}"
            r"(\mathcal{D}) ",
            r"&\quad - \mathrm{AUROC}_{\mathrm{transfer}}(\mathcal{D})",
        ),
        description=(
            "AUROC lost when a probe trained on TriviaQA is applied to a multi-hop set, "
            "relative to a probe trained in-domain."
        ),
        reference=ref_transfer_gap,
    ),
}

FORMULA_ORDER: List[str] = list(FORMULAS)


def get_formula(key: str) -> Formula:
    """Look up a formula by its short name."""
    try:
        return FORMULAS[key]
    except KeyError:
        raise KeyError(f"Unknown formula {key!r}; known: {FORMULA_ORDER}") from None


def label_to_macro(label: str) -> str:
    """``eq:meanlogprob`` -> ``Meanlogprob`` (letters only, LaTeX-safe)."""
    cleaned = "".join(ch for ch in label.replace("eq:", "") if ch.isalpha())
    if not cleaned:
        raise ValueError(f"Label {label!r} yields an empty macro name")
    return cleaned[0].upper() + cleaned[1:]


# --------------------------------------------------------------------------- #
# Emission
# --------------------------------------------------------------------------- #


def render_tex(formulas: Sequence[Formula] = None, *, header: str | None = None) -> str:
    """LaTeX fragment: one numbered ``equation`` per formula with a ``\\label``."""
    formulas = list(formulas) if formulas is not None else [FORMULAS[k] for k in FORMULA_ORDER]
    lines: List[str] = []
    if header:
        lines.append(f"% {header}")
    lines.append("% Generated by qprobe.formulas -- do not edit by hand.")
    lines.append("")
    for formula in formulas:
        lines.append(r"\begin{equation}")
        lines.append(rf"\label{{{formula.key}}}")
        lines.append(formula.latex)
        lines.append(r"\end{equation}")
        lines.append(f"% {formula.title}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_markdown(formulas: Sequence[Formula] = None) -> str:
    """GitHub-friendly markdown: headings + ``$$`` blocks."""
    formulas = list(formulas) if formulas is not None else [FORMULAS[k] for k in FORMULA_ORDER]
    lines: List[str] = [
        "# Formulas",
        "",
        "<!-- Generated by `python scripts/make_paper_assets.py`; do not edit by hand. -->",
        "",
    ]
    for formula in formulas:
        lines.append(f"## {formula.title}")
        lines.append("")
        lines.append("$$")
        lines.append(formula.latex)
        lines.append("$$")
        lines.append("")
        lines.append(formula.description)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_formulas(
    paper_assets_dir: Path | str,
    docs_dir: Path | str,
    *,
    header: str = "",
) -> Dict[str, Path]:
    """Write ``formulas.tex`` and ``docs/formulas.md``; return their paths."""
    paper_dir = Path(paper_assets_dir)
    docs = Path(docs_dir)
    paper_dir.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)

    tex_path = paper_dir / "formulas.tex"
    md_path = docs / "formulas.md"
    tex_path.write_text(render_tex(header=header or None), encoding="utf-8", newline="\n")
    md_path.write_text(render_markdown(), encoding="utf-8", newline="\n")
    return {"tex": tex_path, "markdown": md_path}
