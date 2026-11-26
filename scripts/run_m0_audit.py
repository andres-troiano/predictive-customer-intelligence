#!/usr/bin/env python3
"""Run the M0 dataset feasibility audit and print a short status summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from customer_intelligence.m0.audit import run_m0_audit  # noqa: E402
from customer_intelligence.m0.config import find_repo_root  # noqa: E402


def main() -> int:
    repo = find_repo_root(Path(__file__).resolve())
    result = run_m0_audit(repo_root=repo)
    summary_path = repo / "artifacts" / "m0" / "m0_run_summary.json"
    print(json.dumps(
        {
            "recommendation": result.get("recommendation"),
            "blocker": result.get("blocker"),
            "packages": {
                k: v.get("status") for k, v in result.get("packages", {}).items()
            },
            "summary_path": str(summary_path),
        },
        indent=2,
        default=str,
    ))
    return 0 if result.get("recommendation") != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
