"""Data-free diagrams (matplotlib only; no graphviz binary required).

Three figures, written as SVG + PDF + PNG with fixed metadata so that re-running
on the same code produces **byte-identical** files (asserted by
``tests/test_diagrams.py``):

* ``pipeline``   -- data -> generation -> hidden states -> signals -> probes -> evaluation
* ``tokenpos``   -- prompt tokens, answer tokens, and where TBG / SLT are read
* ``experiment`` -- TriviaQA train/val + the three multi-hop test sets + in-domain probes
"""

from __future__ import annotations

import datetime
import hashlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

DIAGRAM_FORMATS: Tuple[str, ...] = ("svg", "pdf", "png")
# Fixed DPI and fixed build timestamps: rerunning the generator must not dirty
# git, even in a different process on a different day.
DIAGRAM_DPI = 300
# UTC-aware: matplotlib prints the offset, so a naive datetime would embed the
# build machine's timezone. UTC keeps the PDF identical across machines.
FIXED_TIMESTAMP = datetime.datetime(2024, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)

INK = "#1f1f1f"
BOX_FILL = "#eef3f8"
ACCENT_FILL = "#fde7d9"
PROBE_FILL = "#e3f2e8"
MUTED = "#6b7280"
ACCENT = "#d55e00"
BLUE = "#0072b2"
GREEN = "#009e73"


def _fixed_metadata(fmt: str) -> Dict[str, object]:
    """Metadata with no wall-clock or machine-dependent fields."""
    if fmt == "svg":
        return {"Creator": "qprobe", "Date": None}
    if fmt == "pdf":
        return {
            "Creator": "qprobe",
            "Producer": "qprobe",
            "CreationDate": FIXED_TIMESTAMP,
            "ModDate": FIXED_TIMESTAMP,
        }
    return {"Software": "qprobe"}


def save_diagram(fig, stem: Path | str, formats: Sequence[str] = DIAGRAM_FORMATS) -> List[Path]:
    """Save ``fig`` deterministically to ``<stem>.<fmt>`` for each format."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for fmt in formats:
        target = stem.with_suffix(f".{fmt}")
        fig.savefig(
            target,
            format=fmt,
            dpi=DIAGRAM_DPI,
            bbox_inches="tight",
            pad_inches=0.05,
            metadata=_fixed_metadata(fmt),
        )
        written.append(target)
    plt.close(fig)
    return written


def _setup(width: float, height: float):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "svg.hashsalt": "qprobe-diagrams",
        }
    )
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fill: str = BOX_FILL,
    fontsize: float = 8.5,
    bold: bool = False,
) -> Tuple[float, float, float, float]:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.6,rounding_size=1.2",
        linewidth=1.0,
        edgecolor=INK,
        facecolor=fill,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=INK,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
    )
    return (x, y, w, h)


def _arrow(ax, start: Tuple[float, float], end: Tuple[float, float], *, color: str = MUTED) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.0,
            color=color,
            shrinkA=2,
            shrinkB=2,
        )
    )


# --------------------------------------------------------------------------- #
# (a) Pipeline overview
# --------------------------------------------------------------------------- #


def draw_pipeline(stem: Path | str, formats: Sequence[str] = DIAGRAM_FORMATS) -> List[Path]:
    """Data -> generation -> hidden states -> signals -> probes -> evaluation."""
    fig, ax = _setup(12.5, 5.0)
    rows = {
        "data": 78,
        "gen": 55,
        "sig": 32,
        "eval": 8,
    }
    _box(
        ax,
        2,
        rows["data"],
        22,
        14,
        "Closed-book datasets\nTriviaQA / HotpotQA /\n2WikiMultiHopQA / MuSiQue-Ans",
        fill=BOX_FILL,
    )
    _box(
        ax,
        28,
        rows["data"],
        20,
        14,
        "Greedy generation\n(answer + per-token\nlog-probs, entropies)",
    )
    _box(
        ax,
        52,
        rows["data"],
        20,
        14,
        "Hidden-state extraction\nTBG (last prompt token)\nSLT (last answer token)",
    )
    _box(
        ax,
        76,
        rows["data"],
        22,
        14,
        "Probes\nlogistic regression on TBG / SLT\n(layer chosen on TriviaQA val)",
        fill=PROBE_FILL,
    )

    _box(
        ax,
        2,
        rows["sig"],
        42,
        14,
        "Signals (all oriented as ERROR scores)\n"
        "mean log-prob  |  token entropy  |  semantic entropy (N=10)\n"
        "self-consistency  |  verbalized confidence  |  P(True)",
        fill=ACCENT_FILL,
    )
    _box(
        ax,
        52,
        rows["sig"],
        46,
        14,
        "Evaluation\n"
        "AUROC (+ bootstrap CI)  |  AURAC  |  selective accuracy\n"
        "ECE / Brier after Platt scaling  |  cost per question",
        fill=BOX_FILL,
    )
    _box(
        ax,
        22,
        rows["eval"],
        56,
        14,
        "Transfer analysis\n"
        "in-domain reference vs TriviaQA-trained probe  |  transfer gap  |  AUROC by layer",
        fill=BOX_FILL,
    )

    _arrow(ax, (24, rows["data"] + 7), (28, rows["data"] + 7))
    _arrow(ax, (48, rows["data"] + 7), (52, rows["data"] + 7))
    _arrow(ax, (72, rows["data"] + 7), (76, rows["data"] + 7))
    _arrow(ax, (86, rows["data"]), (86, rows["sig"] + 14))
    _arrow(ax, (52, rows["data"] + 2), (30, rows["sig"] + 14))
    _arrow(ax, (23, rows["sig"]), (40, rows["eval"] + 14))
    _arrow(ax, (75, rows["sig"]), (60, rows["eval"] + 14))
    ax.text(50, 97, "QProbe pipeline", ha="center", va="center", fontsize=12, fontweight="bold")
    return save_diagram(fig, stem, formats)


# --------------------------------------------------------------------------- #
# (b) Token positions
# --------------------------------------------------------------------------- #


def draw_token_positions(stem: Path | str, formats: Sequence[str] = DIAGRAM_FORMATS) -> List[Path]:
    """Where TBG and SLT sit relative to the templated prompt and answer."""
    fig, ax = _setup(12.5, 3.8)
    ax.text(
        50,
        94,
        "Token positions used by the two probes",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
    )

    prompt_tokens = ["<|system|>", "...", "<|user|>", "Question:", "...", "Answer:", "<|assistant|>"]
    answer_tokens = ["Paris", "<eos>"]
    n_prompt = len(prompt_tokens)
    n_answer = len(answer_tokens)
    total = n_prompt + n_answer
    left, right = 8, 92
    width = (right - left) / total

    for index, token in enumerate(prompt_tokens):
        x = left + index * width
        _box(ax, x, 52, width - 0.6, 16, token, fill=BOX_FILL, fontsize=7)
    for index, token in enumerate(answer_tokens):
        x = left + (n_prompt + index) * width
        _box(ax, x, 52, width - 0.6, 16, token, fill=ACCENT_FILL, fontsize=7)

    tbg_x = left + (n_prompt - 1) * width + (width - 0.6) / 2
    slt_x = left + (n_prompt + n_answer - 2) * width + (width - 0.6) / 2

    ax.annotate(
        "TBG\n(last prompt token)",
        xy=(tbg_x, 68),
        xytext=(tbg_x, 84),
        ha="center",
        va="center",
        fontsize=8.5,
        color=BLUE,
        arrowprops={"arrowstyle": "-|>", "color": BLUE, "linewidth": 1.2},
    )
    ax.annotate(
        "SLT\n(last answer token\nbefore EOS)",
        xy=(slt_x, 68),
        xytext=(slt_x, 24),
        ha="center",
        va="center",
        fontsize=8.5,
        color=ACCENT,
        arrowprops={"arrowstyle": "-|>", "color": ACCENT, "linewidth": 1.2},
    )
    ax.plot([left, left + n_prompt * width], [46, 46], color=BLUE, linewidth=2)
    ax.text(
        left + n_prompt * width / 2,
        40,
        "prompt (frozen before generation)",
        ha="center",
        va="center",
        fontsize=8,
        color=BLUE,
    )
    ax.plot([left + n_prompt * width, right], [46, 46], color=ACCENT, linewidth=2)
    ax.text(
        left + (n_prompt + n_answer / 2) * width,
        40,
        "generated answer",
        ha="center",
        va="center",
        fontsize=8,
        color=ACCENT,
    )
    ax.text(
        50,
        12,
        "Causal attention makes the TBG vector identical for any answer, so a probe on it is question-only.",
        ha="center",
        va="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    return save_diagram(fig, stem, formats)


# --------------------------------------------------------------------------- #
# (c) Experiment design
# --------------------------------------------------------------------------- #


def draw_experiment(stem: Path | str, formats: Sequence[str] = DIAGRAM_FORMATS) -> List[Path]:
    """TriviaQA fit data, three transfer sets, and the in-domain reference."""
    fig, ax = _setup(12.5, 4.8)
    ax.text(
        50,
        96,
        "Experiment design",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
    )

    _box(
        ax,
        3,
        62,
        28,
        22,
        "TriviaQA\n\n"
        "train: probe fit (scaler, weights)\n"
        "val: layer + C selection, Platt scaling\n"
        "test: in-domain reference AUROC",
        fill=PROBE_FILL,
        fontsize=8,
    )
    _box(ax, 38, 70, 24, 14, "TBG / SLT features\nfrom the frozen LLM", fill=BOX_FILL)
    _box(
        ax,
        68,
        62,
        28,
        22,
        "TriviaQA-trained probe\n\nfrozen after validation\n(never sees target labels)",
        fill=BOX_FILL,
    )

    _box(
        ax,
        3,
        20,
        28,
        22,
        "In-domain reference probes\n\ntrain/val/test on each target\n(same protocol, target labels)",
        fill=ACCENT_FILL,
    )
    _box(
        ax,
        38,
        20,
        24,
        22,
        "Transfer test sets\n\nHotpotQA\n2WikiMultiHopQA\nMuSiQue-Ans",
        fill=BOX_FILL,
    )
    _box(
        ax,
        68,
        20,
        28,
        22,
        "Scores\n\nAUROC per detector\n+ transfer gap\nper dataset",
        fill=BOX_FILL,
    )

    _arrow(ax, (31, 73), (38, 77))
    _arrow(ax, (62, 77), (68, 73))
    _arrow(ax, (82, 62), (82, 42))
    _arrow(ax, (31, 31), (38, 31))
    _arrow(ax, (62, 31), (68, 31))
    _arrow(ax, (50, 70), (50, 42))
    return save_diagram(fig, stem, formats)


DIAGRAMS = {
    "pipeline": draw_pipeline,
    "tokenpos": draw_token_positions,
    "experiment": draw_experiment,
}


def write_diagrams(
    docs_dir: Path | str,
    paper_assets_dir: Path | str | None = None,
) -> Dict[str, List[Path]]:
    """Write all three diagrams to ``docs/diagrams`` and copy into paper assets."""
    import shutil

    docs = Path(docs_dir) / "diagrams"
    docs.mkdir(parents=True, exist_ok=True)
    outputs: Dict[str, List[Path]] = {}
    for name, drawer in DIAGRAMS.items():
        written = drawer(docs / name)
        outputs[name] = written
        if paper_assets_dir is not None:
            paper_diagrams = Path(paper_assets_dir) / "diagrams"
            paper_diagrams.mkdir(parents=True, exist_ok=True)
            for path in written:
                shutil.copyfile(path, paper_diagrams / path.name)
    return outputs


def sha256(path: Path | str) -> str:
    """SHA-256 of a file (used by the byte-identical test)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
