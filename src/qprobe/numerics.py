"""Numerical-safety helpers shared by generation and hidden-state extraction.

T4 GPUs run in float16, which can produce inf/NaN logits or activations. Those
must never be written to features silently: a detected non-finite tensor raises
:class:`NonFiniteError`, which the pipeline turns into either a float32 retry or
a loud abort.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class NonFiniteError(RuntimeError):
    """Raised when a forward pass produces inf/NaN logits or activations."""

    def __init__(self, where: str, dtype: str = "", detail: str = "") -> None:
        self.where = where
        self.dtype = dtype
        message = (
            f"Non-finite values detected in {where}"
            + (f" (dtype={dtype})" if dtype else "")
            + (f": {detail}" if detail else "")
            + ". Re-run this model in float32 or fix the input; NaN features are never written."
        )
        super().__init__(message)


def check_finite(tensor: Any, where: str) -> Any:
    """Raise :class:`NonFiniteError` if ``tensor`` contains inf/NaN; else return it."""
    import torch

    if not torch.isfinite(tensor).all():
        bad = int((~torch.isfinite(tensor)).sum().item())
        raise NonFiniteError(where, dtype=str(tensor.dtype), detail=f"{bad} non-finite element(s)")
    return tensor


def check_finite_numpy(array: Any, where: str) -> Any:
    """numpy variant of :func:`check_finite`."""
    import numpy as np

    arr = np.asarray(array)
    if not np.isfinite(arr).all():
        bad = int((~np.isfinite(arr)).sum())
        raise NonFiniteError(where, dtype=str(arr.dtype), detail=f"{bad} non-finite element(s)")
    return arr


def resolve_device(device: str = "auto") -> str:
    """Resolve ``"auto"`` and downgrade a CUDA request when no GPU is present."""
    if device is None or str(device).lower() == "auto":
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover
            return "cpu"
    if str(device).startswith("cuda"):
        try:
            import torch

            if not torch.cuda.is_available():
                logger.warning("CUDA requested on a CPU-only build; falling back to cpu")
                return "cpu"
        except Exception:  # pragma: no cover
            return "cpu"
    return str(device)


def dtype_for_device(device: str, requested: str = "float16") -> str:
    """float16 is only safe on CUDA for these models; CPU gets float32."""
    return "float32" if str(device).startswith("cpu") else requested


def describe_device(device: str) -> str:
    """Human-readable device label for logs and manifests."""
    if str(device).startswith("cuda"):
        try:
            import torch

            index = int(str(device).split(":")[-1]) if ":" in str(device) else 0
            return f"{device} ({torch.cuda.get_device_name(index)})"
        except Exception:  # pragma: no cover
            return str(device)
    return str(device)
