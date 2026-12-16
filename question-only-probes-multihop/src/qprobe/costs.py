"""Forward-pass counters and wall-clock timers per method.

The TBG probe cost is 1 prompt forward pass and no generation;
make sure the cost table states that plainly and is computed from
the counters, not typed in.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List

logger = logging.getLogger(__name__)


class CostTracker:
    """Track forward passes and wall-clock time per method."""

    def __init__(self):
        self.counters: Dict[str, int] = {}  # method -> count
        self.wall_clock: Dict[str, float] = {}  # method -> seconds
        self.per_question: Dict[str, List[float]] = (  # method -> list of per-question times
            {}
        )

    def start_method(self, method: str) -> None:
        """Start timing a method."""
        if method not in self.counters:
            self.counters[method] = 0
        if method not in self.wall_clock:
            self.wall_clock[method] = 0.0
        if method not in self.per_question:
            self.per_question[method] = []
        self._method_start = time.time()

    def stop_method(self, method: str, n_questions: int = 1) -> None:
        """Stop timing a method and record counters.

        Args:
            method: method name
            n_questions: number of questions processed (for per-question avg)
        """
        elapsed = time.time() - getattr(self, "_method_start", 0)
        self.wall_clock[method] += elapsed
        self.per_question[method].append(elapsed / n_questions if n_questions > 0 else 0.0)
        logger.info(f"Method {method}: {elapsed:.2f}s for {n_questions} questions")

    def increment_counter(self, method: str, count: int = 1) -> None:
        """Increment the forward-pass counter for a method."""
        self.counters[method] = self.counters.get(method, 0) + count

    def get_summary(self) -> Dict[str, Any]:
        """Return cost summary dict."""
        summary: Dict[str, Any] = {}
        for method in self.counters:
            avg_time = (
                np.mean(self.per_question[method])
                if self.per_question[method]
                else 0.0
            )
            summary[method] = {
                "forward_passes": self.counters[method],
                "total_wall_clock": self.wall_clock[method],
                "avg_per_question_seconds": avg_time,
                "per_question_times": self.per_question[method],
            }
        return summary


def compute_cost_table(
    trackers: Dict[str, CostTracker],
    dataset_names: List[str],
) -> Dict[str, Any]:
    """Compute cost table across datasets.

    Args:
        trackers: dict of method_name -> CostTracker
        dataset_names: list of dataset names

    Returns:
        cost_table: dict with per-method, per-dataset stats
    """
    cost_table: Dict[str, Any] = {
        "methods": {},
        "datasets": dataset_names,
    }

    for method, tracker in trackers.items():
        cost_table["methods"][method] = {
            "forward_passes": tracker.counters,
            "wall_clock": tracker.wall_clock,
            "avg_per_question": {},
        }

        for dataset in dataset_names:
            if dataset in tracker.per_question:
                times = tracker.per_question[dataset]
                if times:
                    cost_table["methods"][method]["avg_per_question"][dataset] = (
                        float(np.mean(times))
                        if times
                        else 0.0
                    )
                else:
                    cost_table["methods"][method]["avg_per_question"][dataset] = 0.0
            else:
                cost_table["methods"][method]["avg_per_question"][dataset] = 0.0

    return cost_table
