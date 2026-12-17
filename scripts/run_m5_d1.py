#!/usr/bin/env python3
"""Run M5.D1: POST HOC / EXPLORATORY interpretation diagnostics on accepted M5.C frames.

Usage:
  run_m5_d1.py --stage diagnostics   # verify freeze/spec, compute diagnostics, re-verify
  run_m5_d1.py --stage report        # write the local milestone report from artifacts/m5/d1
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
    ap.add_argument("--stage", choices=["diagnostics", "report"], required=True)
    args = ap.parse_args(argv)

    from customer_intelligence.m0.config import find_repo_root
    from customer_intelligence.m5.pipeline_d1 import load_d1_config

    d1 = load_d1_config(repo_root=find_repo_root(Path(__file__).resolve()))
    if args.stage == "diagnostics":
        from customer_intelligence.m5.pipeline_d1 import run_m5_d1

        res = run_m5_d1(d1)
    else:
        from customer_intelligence.m5.report_d1 import write_report

        res = write_report(d1)
    print(json.dumps({k: v for k, v in res.items() if k in ("ok", "milestone", "runtime_seconds", "report_path", "freeze")}, indent=2, default=str))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
