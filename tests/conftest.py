"""Shared fixtures. The default suite is CPU-only, no downloads, no models."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _hub_reachable(host: str = "huggingface.co", port: int = 443, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def hub_reachable() -> bool:
    return _hub_reachable()


@pytest.fixture(scope="session")
def tiny_model(hub_reachable):
    """Load the tiny random Llama once (integration tests only)."""
    if not hub_reachable:
        pytest.skip("Hugging Face Hub is unreachable; skipping tiny-model integration test")
    import warnings

    warnings.filterwarnings("ignore")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL, use_fast=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(TINY_MODEL, attn_implementation="sdpa")
    model.eval()
    return model, tokenizer


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def toy_metrics() -> tuple[np.ndarray, np.ndarray]:
    """Separable-ish toy scores/labels with ties."""
    labels = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=int)
    scores = np.array([0.1, 0.4, 0.9, 0.6, 0.2, 0.6, 0.3, 0.8], dtype=float)
    return scores, labels


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT
