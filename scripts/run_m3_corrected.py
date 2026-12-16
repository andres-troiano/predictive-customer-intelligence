#!/usr/bin/env python3
"""Run corrected M3.B optimization grid and M3.C reproduction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from customer_intelligence.m0.config import find_repo_root  # noqa: E402
from customer_intelligence.m3_corrected.config import load_m3_corrected_config  # noqa: E402
from customer_intelligence.m3_corrected.pipeline import run_m3_corrected  # noqa: E402


def main() -> int:
    repo = find_repo_root(Path(__file__).resolve())
    cfg = load_m3_corrected_config(repo_root=repo)
    result = run_m3_corrected(cfg)
    compact = {
        "status": result["status"],
        "elapsed_seconds": result["elapsed_seconds"],
        "primary": {
            L: result["results_by_landmark"][L]["primary_comparison"]
            for L in result["results_by_landmark"]
        },
        "selected": {
            L: {
                spec: {
                    "C": result["results_by_landmark"][L]["selected"][spec]["C"],
                    "accepted": result["results_by_landmark"][L]["selected"][spec]["accepted"],
                    "objective_sum": result["results_by_landmark"][L]["selected"][spec]["objective_sum"],
                }
                for spec in ("temporal", "full")
            }
            for L in result["results_by_landmark"]
        },
    }
    print(json.dumps(compact, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
