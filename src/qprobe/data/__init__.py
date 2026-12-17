"""Data loading, schema, labels and splits.

``qprobe.data.labels`` / ``qprobe.data.splits`` are dependency-light; the
loaders (which need ``datasets``) are resolved lazily so importing this package
never pulls in a heavy dependency.
"""

from __future__ import annotations

import importlib
from typing import Any

from .schema import Example

__all__ = [
    "Example",
    "labels",
    "splits",
    "loaders",
    "load_dataset_split",
    "load_triviaqa",
    "load_hotpotqa",
    "load_twikimultihop",
    "load_musique",
]

_SUBMODULES = frozenset({"labels", "splits", "loaders", "schema"})
_ATTRIBUTES = {
    "load_dataset_split": ("loaders", "load_dataset_split"),
    "load_triviaqa": ("loaders", "load_triviaqa"),
    "load_hotpotqa": ("loaders", "load_hotpotqa"),
    "load_twikimultihop": ("loaders", "load_twikimultihop"),
    "load_musique": ("loaders", "load_musique"),
}


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name in _ATTRIBUTES:
        module_name, attribute = _ATTRIBUTES[name]
        module = importlib.import_module(f".{module_name}", __name__)
        value = getattr(module, attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
