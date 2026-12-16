# qprobe - Question-only probes for hallucination detection on multi-hop QA

from __future__ import annotations

import logging

from . import (
    config,
    costs,
    data,
    entailment,
    generate,
    hidden,
    metrics,
    models,
    plots,
    probes,
    prompts,
    sampling,
    signals,
    tables,
    utils,
)

__all__ = [
    "config",
    "utils",
    "data",
    "models",
    "prompts",
    "generate",
    "hidden",
    "sampling",
    "entailment",
    "signals",
    "probes",
    "metrics",
    "costs",
    "plots",
    "tables",
]

logger = logging.getLogger(__name__)


def main():
    """Entry point for qprobe package."""
    print("qprobe - Question-only probes for hallucination detection")
    print("Use 'python -m qprobe.help' for available commands")
