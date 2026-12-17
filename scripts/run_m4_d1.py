#!/usr/bin/env python3
"""Run M4.D1 structured H150 renewal experiment and C2 interpretation corrections."""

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
    from customer_intelligence.m4.config_d1 import load_m4_d1_config
    from customer_intelligence.m4.pipeline_d1 import run_m4_d1

    repo = find_repo_root(Path(__file__).resolve())
    cfg = load_m4_d1_config(repo_root=repo)
    result = run_m4_d1(cfg)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
