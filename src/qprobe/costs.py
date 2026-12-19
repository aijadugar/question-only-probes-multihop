"""Forward-pass / generated-token counters and wall-clock timers.

Every cost printed in the paper is computed from these counters, never typed.
The TBG probe's cost is exactly one prompt forward pass and zero generated
tokens per question; the cost table states that plainly because it is measured
here, not asserted.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

METHOD_TBG = "tbg_probe"
METHOD_SLT = "slt_probe"
METHOD_MEAN_LOGPROB = "mean_logprob"
METHOD_TOKEN_ENTROPY = "token_entropy"
METHOD_SEMANTIC_ENTROPY = "semantic_entropy"
METHOD_SELF_CONSISTENCY = "self_consistency"
METHOD_VERBALIZED = "verbalized_confidence"
METHOD_PTRUE = "ptrue"
METHOD_GENERATION = "greedy_generation"

ALL_METHODS: Tuple[str, ...] = (
    METHOD_TBG,
    METHOD_SLT,
    METHOD_MEAN_LOGPROB,
    METHOD_TOKEN_ENTROPY,
    METHOD_SEMANTIC_ENTROPY,
    METHOD_SELF_CONSISTENCY,
    METHOD_VERBALIZED,
    METHOD_PTRUE,
)

# The methods the pipeline actually times and records. mean_logprob and
# token_entropy are read from the same greedy generation pass, so they have no
# separate tracker entry. The cost table keeps a row for every method in this
# list; a stage that never ran shows "--" (missing), never 0.
RECORDED_METHODS: Tuple[str, ...] = (
    METHOD_GENERATION,
    METHOD_TBG,
    METHOD_SLT,
    METHOD_SEMANTIC_ENTROPY,
    METHOD_SELF_CONSISTENCY,
    METHOD_VERBALIZED,
    METHOD_PTRUE,
)


@dataclass
class CostEntry:
    """Counters accumulated for one (method, dataset) pair."""

    method: str
    dataset: str
    n_questions: int = 0
    forward_passes: int = 0
    generated_tokens: int = 0
    seconds: float = 0.0
    gpu_memory_peak_mb: Optional[float] = None

    def add(
        self,
        *,
        n_questions: int = 0,
        forward_passes: int = 0,
        generated_tokens: int = 0,
        seconds: float = 0.0,
        gpu_memory_peak_mb: Optional[float] = None,
    ) -> None:
        self.n_questions += int(n_questions)
        self.forward_passes += int(forward_passes)
        self.generated_tokens += int(generated_tokens)
        self.seconds += float(seconds)
        if gpu_memory_peak_mb is not None:
            peak = float(gpu_memory_peak_mb)
            if self.gpu_memory_peak_mb is None:
                self.gpu_memory_peak_mb = peak
            else:
                self.gpu_memory_peak_mb = max(self.gpu_memory_peak_mb, peak)

    def to_dict(self) -> Dict[str, Any]:
        questions = self.n_questions
        return {
            "method": self.method,
            "dataset": self.dataset,
            "n_questions": questions,
            "forward_passes": self.forward_passes,
            "generated_tokens": self.generated_tokens,
            "seconds": self.seconds,
            "forward_passes_per_question": (self.forward_passes / questions)
            if questions
            else float("nan"),
            "generated_tokens_per_question": (self.generated_tokens / questions)
            if questions
            else float("nan"),
            "seconds_per_question": (self.seconds / questions) if questions else float("nan"),
            "gpu_memory_peak_mb": self.gpu_memory_peak_mb,
        }


class CostTracker:
    """Accumulate counters per (method, dataset) and time code blocks."""

    def __init__(self) -> None:
        self._entries: Dict[Tuple[str, str], CostEntry] = {}
        self._open: Dict[Tuple[str, str], float] = {}

    def entry(self, method: str, dataset: str) -> CostEntry:
        key = (method, dataset)
        if key not in self._entries:
            self._entries[key] = CostEntry(method=method, dataset=dataset)
        return self._entries[key]

    def record(
        self,
        method: str,
        dataset: str,
        *,
        n_questions: int,
        forward_passes: int = 0,
        generated_tokens: int = 0,
        seconds: float = 0.0,
        gpu_memory_peak_mb: Optional[float] = None,
    ) -> None:
        """Add measured counts for a completed chunk of work."""
        self.entry(method, dataset).add(
            n_questions=n_questions,
            forward_passes=forward_passes,
            generated_tokens=generated_tokens,
            seconds=seconds,
            gpu_memory_peak_mb=gpu_memory_peak_mb,
        )

    def is_empty(self) -> bool:
        return not self._entries

    # ---- timing context -------------------------------------------------- #

    class _Timer:
        def __init__(self, tracker: "CostTracker", method: str, dataset: str) -> None:
            self.tracker = tracker
            self.method = method
            self.dataset = dataset
            self.start = 0.0

        def __enter__(self) -> "CostTracker._Timer":
            self.start = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            elapsed = time.perf_counter() - self.start
            entry = self.tracker.entry(self.method, self.dataset)
            entry.seconds += elapsed
            return False

        @property
        def elapsed(self) -> float:
            return time.perf_counter() - self.start

    def timer(self, method: str, dataset: str) -> "CostTracker._Timer":
        """``with tracker.timer(method, dataset): ...`` adds elapsed seconds."""
        return self._Timer(self, method, dataset)

    # ---- reporting ------------------------------------------------------- #

    def summary(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """``{method: {dataset: metrics}}`` with per-question rates."""
        out: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for (method, dataset), entry in sorted(self._entries.items()):
            out.setdefault(method, {})[dataset] = entry.to_dict()
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entries": [
                entry.to_dict()
                for entry in sorted(self._entries.values(), key=lambda e: (e.method, e.dataset))
            ]
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CostTracker":
        tracker = cls()
        for row in payload.get("entries", []):
            entry = tracker.entry(row["method"], row["dataset"])
            entry.add(
                n_questions=row.get("n_questions", 0),
                forward_passes=row.get("forward_passes", 0),
                generated_tokens=row.get("generated_tokens", 0),
                seconds=row.get("seconds", 0.0),
                gpu_memory_peak_mb=row.get("gpu_memory_peak_mb"),
            )
        return tracker

    def merge(self, other: "CostTracker") -> None:
        """Add ``other``'s counters into this tracker (sums)."""
        for (method, dataset), entry in other._entries.items():
            self.entry(method, dataset).add(
                n_questions=entry.n_questions,
                forward_passes=entry.forward_passes,
                generated_tokens=entry.generated_tokens,
                seconds=entry.seconds,
                gpu_memory_peak_mb=entry.gpu_memory_peak_mb,
            )

    def replace(self, other: "CostTracker") -> None:
        """Replace entries for every ``(method, dataset)`` present in ``other``.

        Used both to roll a stage's fresh tracker into the process-wide one and
        to merge persisted stage snapshots: the latest measurement for a key
        wins, so re-running a stage never double counts.
        """
        for key, entry in other._entries.items():
            self._entries[key] = CostEntry(
                method=entry.method,
                dataset=entry.dataset,
                n_questions=entry.n_questions,
                forward_passes=entry.forward_passes,
                generated_tokens=entry.generated_tokens,
                seconds=entry.seconds,
                gpu_memory_peak_mb=entry.gpu_memory_peak_mb,
            )


def cost_table_rows(
    summary: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    methods: Optional[Iterable[str]] = None,
    datasets: Optional[Iterable[str]] = None,
    include_missing: bool = True,
) -> List[Dict[str, Any]]:
    """One row per (method, dataset): forward passes, seconds and GPU peak.

    When ``include_missing`` is true a (method, dataset) with no tracker record
    still gets a row, with ``None`` values and ``"measured": False``. The table
    renders those as ``--``, so a stage that never ran is visibly missing rather
    than reported as zero cost.
    """
    method_list = list(methods) if methods is not None else sorted(summary)
    dataset_list = list(datasets) if datasets is not None else sorted(
        {dataset for per_method in summary.values() for dataset in per_method}
    )
    rows: List[Dict[str, Any]] = []
    for method in method_list:
        for dataset in dataset_list:
            record = summary.get(method, {}).get(dataset)
            if record is None:
                if not include_missing:
                    continue
                rows.append(
                    {
                        "method": method,
                        "dataset": dataset,
                        "n_questions": None,
                        "forward_passes": None,
                        "generated_tokens": None,
                        "seconds": None,
                        "forward_passes_per_question": None,
                        "generated_tokens_per_question": None,
                        "seconds_per_question": None,
                        "gpu_memory_peak_mb": None,
                        "measured": False,
                    }
                )
                continue
            rows.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "n_questions": record["n_questions"],
                    "forward_passes": record["forward_passes"],
                    "generated_tokens": record["generated_tokens"],
                    "seconds": record["seconds"],
                    "forward_passes_per_question": record["forward_passes_per_question"],
                    "generated_tokens_per_question": record["generated_tokens_per_question"],
                    "seconds_per_question": record["seconds_per_question"],
                    "gpu_memory_peak_mb": record.get("gpu_memory_peak_mb"),
                    "measured": True,
                }
            )
    return rows


def forward_passes_for(
    *, n_questions: int, n_samples: int = 0, n_answer_tokens: int = 0, probe: bool = False
) -> int:
    """Analytic forward-pass count for one method (used as a cross-check)."""
    if probe:
        return n_questions
    return n_questions * (1 + n_samples) if n_samples else n_questions * max(1, n_answer_tokens)
