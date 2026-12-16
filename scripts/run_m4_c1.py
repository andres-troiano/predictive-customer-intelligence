#!/usr/bin/env python3
"""Run M4.C1 monetary infrastructure, baselines, Ridge, and direct HGB."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from customer_intelligence.m0.config import find_repo_root  # noqa: E402
from customer_intelligence.m4.config import load_m4_c1_config  # noqa: E402
from customer_intelligence.m4.pipeline import run_m4_c1  # noqa: E402


def main() -> int:
    repo = find_repo_root(Path(__file__).resolve())
    cfg = load_m4_c1_config(repo_root=repo)
    result = run_m4_c1(cfg)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
