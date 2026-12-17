#!/usr/bin/env python3
"""Run M3.C survival model evaluation and interpretation (frozen predictions)."""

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
    from customer_intelligence.m3c.config import load_m3c_config
    from customer_intelligence.m3c.pipeline import run_m3c

    repo = find_repo_root(Path(__file__).resolve())
    cfg = load_m3c_config(repo_root=repo)
    result = run_m3c(cfg)
    compact = {
        "milestone": result["milestone"],
        "status": result["status"],
        "elapsed_seconds": result["resource_use"]["elapsed_seconds"],
        "integrity_ok": {
            L: {
                "alignment": result["results_by_landmark"][L]["integrity"]["alignment"]["ok"],
                "reproduction": result["results_by_landmark"][L]["integrity"]["reproduction"]["ok"],
                "reconcile": result["results_by_landmark"][L]["integrity"]["m3b_metric_reconciliation"]["ok"],
            }
            for L in result["results_by_landmark"]
        },
        "h150_ece_full": {
            L: result["results_by_landmark"][L]["calibration"]["H150"]["models"]["full"]["ece"]["ece"]
            for L in result["results_by_landmark"]
        },
        "bootstrap_full_over_km": {
            L: result["results_by_landmark"][L]["bootstrap"]["mean_daily_brier_improvements"]["pairs"][
                "full_over_km"
            ]
            for L in result["results_by_landmark"]
        },
    }
    print(json.dumps(compact, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
