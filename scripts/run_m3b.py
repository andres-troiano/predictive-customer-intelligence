#!/usr/bin/env python3
"""Run M3.B nested discrete-time logistic survival models vs KM baseline."""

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
    from customer_intelligence.m3b.config import load_m3b_config
    from customer_intelligence.m3b.pipeline import run_m3b

    repo = find_repo_root(Path(__file__).resolve())
    cfg = load_m3b_config(repo_root=repo)
    result = run_m3b(cfg)
    print(json.dumps({
        "milestone": result["milestone"],
        "status": result["status"],
        "elapsed_seconds": result["resource_use"]["elapsed_seconds"],
        "structural_decision": result["structural_entitlement"]["decision"],
        "primary": {
            L: result["results_by_landmark"][L]["primary_comparison"]
            for L in result["results_by_landmark"]
        },
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
