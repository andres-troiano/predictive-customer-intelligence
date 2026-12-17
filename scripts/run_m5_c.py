#!/usr/bin/env python3
"""Run M5.C: outcome-blind preflight, then gated held-out evaluation.

Usage:
  run_m5_c.py --stage preflight   # never reads held-out outcomes
  run_m5_c.py --stage evaluate    # requires a completed preflight record
  run_m5_c.py --stage report      # writes the local milestone report from artifacts
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from customer_intelligence.script_cli import make_parser  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = make_parser(description=__doc__)
    ap.add_argument("--stage", choices=["preflight", "evaluate", "report"], required=True)
    ap.add_argument(
        "--smoke-n-boot",
        type=int,
        default=None,
        help="engineering smoke run; outputs go to an isolated _smoke directory",
    )
    args = ap.parse_args(argv)

    from customer_intelligence.m0.config import find_repo_root
    from customer_intelligence.m5.config_c import load_m5_c_config

    repo = find_repo_root(Path(__file__).resolve())
    cfg = load_m5_c_config(repo_root=repo)
    if args.stage == "preflight":
        from customer_intelligence.m5.pipeline_c import run_preflight_stage

        res = run_preflight_stage(cfg)
    elif args.stage == "evaluate":
        from customer_intelligence.m5.pipeline_c import run_evaluation_stage

        res = run_evaluation_stage(cfg, smoke_n_boot=args.smoke_n_boot)
    else:
        from customer_intelligence.m5.report_c import write_report

        res = write_report(cfg)
    print(json.dumps({k: v for k, v in res.items() if k in ("ok", "stage", "issues", "evaluation_specification_sha256", "first_outcome_access_utc", "runtime_seconds", "report_path")}, indent=2, default=str))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
