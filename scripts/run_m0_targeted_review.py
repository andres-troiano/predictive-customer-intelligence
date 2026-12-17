#!/usr/bin/env python3
"""Run the M0 targeted feasibility review and print a short status summary."""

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
    from customer_intelligence.m0.targeted_review import run_targeted_review

    summary = run_targeted_review(repo_root=find_repo_root(Path(__file__).resolve()))
    print(json.dumps(summary, indent=2, default=str))
    return 0 if summary.get("temporal_passed") and summary.get("invalid_prior_rejected") else 2


if __name__ == "__main__":
    raise SystemExit(main())
