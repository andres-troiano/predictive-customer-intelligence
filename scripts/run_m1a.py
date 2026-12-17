#!/usr/bin/env python3
"""Run M1.A source normalization, dbt models, and reconciliation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from customer_intelligence.script_cli import make_parser  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = make_parser(description=__doc__)
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Reuse existing interim Parquet if present.",
    )
    args = parser.parse_args(argv)

    from customer_intelligence.data.config import load_m1a_config
    from customer_intelligence.data.pipeline import run_m1a
    from customer_intelligence.m0.config import find_repo_root

    repo = find_repo_root(Path(__file__).resolve())
    cfg = load_m1a_config(repo_root=repo)
    result = run_m1a(cfg, skip_ingest=args.skip_ingest)
    print(
        json.dumps(
            {
                "wall_seconds": result["wall_seconds"],
                "population_c": result["reconciliation"]["population_c"],
                "monetary": result["reconciliation"]["monetary_reconciliation"],
                "summary_path": str(cfg.artifacts_dir / "m1a_run_summary.json"),
            },
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
