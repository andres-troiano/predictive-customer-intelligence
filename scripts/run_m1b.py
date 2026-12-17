#!/usr/bin/env python3
"""Run M1.B subscription lifecycle reconstruction and diagnostics."""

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

    from customer_intelligence.lifecycle.config import load_m1b_config
    from customer_intelligence.lifecycle.pipeline import run_m1b
    from customer_intelligence.m0.config import find_repo_root

    repo = find_repo_root(Path(__file__).resolve())
    cfg = load_m1b_config(repo_root=repo)
    result = run_m1b(cfg)
    print(
        json.dumps(
            {
                "wall_seconds": result["wall_seconds"],
                "n_population_c": result["reconstruction"]["n_population_c_customers"],
                "n_episodes": result["reconstruction"]["n_episodes"],
                "acquisition_anchor": result["reconstruction"]["acquisition_anchor"],
                "sensitivity": result["reconstruction"]["same_day_sensitivity"],
                "fixed_horizon": result["reconstruction"]["fixed_horizon_diagnostics"],
                "summary_path": str(cfg.artifacts_dir / "m1b_run_summary.json"),
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
