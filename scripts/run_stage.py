#!/usr/bin/env python
"""CLI entry point for the QProbe pipeline (thin wrapper around ``qprobe.cli``).

Usage:
    python scripts/run_stage.py --smoke --dry-run
    python scripts/run_stage.py --smoke
    python scripts/run_stage.py --stage generate --model qwen25_3b
    python scripts/run_stage.py --all --datasets triviaqa hotpotqa
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from a checkout without `pip install -e .` first.
SRC = Path(__file__).resolve().parent.parent / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qprobe.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
