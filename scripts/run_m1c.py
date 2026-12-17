#!/usr/bin/env python3
"""Run M1.C point-in-time analytical landmark dataset construction."""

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

    from customer_intelligence.landmarks.config import load_m1c_config
    from customer_intelligence.landmarks.pipeline import run_m1c
    from customer_intelligence.m0.config import find_repo_root

    repo = find_repo_root(Path(__file__).resolve())
    cfg = load_m1c_config(repo_root=repo)
    result = run_m1c(cfg)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
