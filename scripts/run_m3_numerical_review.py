#!/usr/bin/env python3
"""Run bounded M3 numerical convergence and feature-integrity review."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from customer_intelligence.script_cli import parse_no_args  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parse_no_args(description=__doc__, argv=argv)

    from customer_intelligence.m0.config import find_repo_root
    from customer_intelligence.m3_numerical_review.pipeline import run_numerical_review

    repo = find_repo_root(Path(__file__).resolve())
    result = run_numerical_review(repo_root=repo)
    print(json.dumps(result["key_findings_preview"], indent=2, default=str))
    print(json.dumps({"elapsed_seconds": result["elapsed_seconds"], "status": result["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
