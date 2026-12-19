#!/usr/bin/env python
"""Generate every paper asset from real results (or ``--demo`` synthetic data).

    python scripts/make_paper_assets.py            # real results only
    python scripts/make_paper_assets.py --demo     # CPU proof, synthetic inputs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qprobe.config import REPO_ROOT  # noqa: E402
from qprobe.paper import build_assets  # noqa: E402
from qprobe.utils import configure_logging  # noqa: E402

# The final line is derived from the results' own run_meta.json (see
# qprobe.paper.build_assets); an unknown mode falls back to the demo label so
# the script can never claim "REAL RESULTS" for something it cannot vouch for.
MODE_LINES = {
    "demo": "SYNTHETIC DEMO -- NOT RESULTS",
    "smoke": "SMOKE RUN -- NOT FINAL RESULTS",
    "full": "REAL RESULTS",
}


def mode_line(mode: str | None) -> str:
    return "Mode: " + MODE_LINES.get(mode or "demo", MODE_LINES["demo"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build formulas, diagrams, figures, tables and values.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Build from clearly-labelled SYNTHETIC data into results_demo/ and paper_assets_demo/.",
    )
    parser.add_argument("--results-dir", default=None, help="Override the results directory.")
    parser.add_argument("--paper-assets-dir", default=None, help="Override the assets output directory.")
    parser.add_argument(
        "--docs-dir", default=None, help="Override the docs directory (formulas.md, diagrams/)."
    )
    parser.add_argument(
        "--no-zip", action="store_true", help="Skip writing the Overleaf bundle zip."
    )
    parser.add_argument(
        "--no-compile", action="store_true", help="Skip the optional LaTeX compile."
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    configure_logging(args.log_level.upper())

    try:
        outputs = build_assets(
            results_dir=args.results_dir,
            demo=args.demo,
            repo_root=REPO_ROOT,
            paper_assets_dir=args.paper_assets_dir,
            docs_dir=args.docs_dir,
            bundle=not args.no_zip,
            compile_paper=not args.no_compile,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(outputs, indent=2, default=str))
    compile_status = outputs.get("compile", {})
    if isinstance(compile_status, dict):
        status = compile_status.get("status")
        if status == "skipped":
            print(f"\nLaTeX compile: SKIPPED ({compile_status.get('reason')})")
        elif status == "ok":
            print(f"\nLaTeX compile: OK ({compile_status.get('engine')})")
        else:
            print(
                "\nERROR: LaTeX compile FAILED in the bundle folder:\n"
                + str(compile_status.get("log_tail", "no log captured")),
                file=sys.stderr,
            )
            print("\n" + mode_line(outputs.get("mode")))
            return 1
    print("\n" + mode_line(outputs.get("mode")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
