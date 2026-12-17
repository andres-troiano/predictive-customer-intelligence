#!/usr/bin/env python3
"""Run the canonical corrected M3 survival experiment.

Default mode depends only on approved M3.A (+ M1.C structured flags).
Optional historical comparison against original M3.B artifacts:

  uv run python scripts/run_m3_corrected.py --compare-historical
  uv run python scripts/run_m3_corrected.py --compare-historical-only
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from customer_intelligence.script_cli import make_parser  # noqa: E402


def _compact_canonical(result: dict) -> dict:
    by_l = result["results_by_landmark"]
    return {
        "status": result["status"],
        "mode": result.get("mode", "canonical"),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "customer_ordering": result.get("customer_ordering"),
        "primary": {L: by_l[L]["primary_comparison"] for L in by_l},
        "selected": {
            L: {
                spec: {
                    "C": by_l[L]["selected"][spec]["C"],
                    "accepted": by_l[L]["selected"][spec]["accepted"],
                    "objective_sum": by_l[L]["selected"][spec]["objective_sum"],
                }
                for spec in ("temporal", "full")
            }
            for L in by_l
        },
        "compare_historical_requested": bool(
            result.get("compare_historical_requested")
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = make_parser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to an m3_corrected JSON config.",
    )
    parser.add_argument(
        "--compare-historical",
        action="store_true",
        help=(
            "After canonical fit/eval, also write original_vs_corrected.json "
            "using historical M3.B artifacts (key-aligned)."
        ),
    )
    parser.add_argument(
        "--compare-historical-only",
        action="store_true",
        help=(
            "Skip training; compare existing canonical interim outputs to "
            "historical M3.B artifacts."
        ),
    )
    args = parser.parse_args(argv)
    if args.compare_historical and args.compare_historical_only:
        parser.error(
            "use only one of --compare-historical / --compare-historical-only"
        )

    from customer_intelligence.m0.config import find_repo_root
    from customer_intelligence.m3_corrected.config import load_m3_corrected_config
    from customer_intelligence.m3_corrected.historical_compare import (
        HistoricalArtifactsMissing,
        run_historical_comparison,
    )
    from customer_intelligence.m3_corrected.pipeline import run_m3_corrected

    if args.config is not None:
        cfg_path = args.config.expanduser().resolve()
        # Isolated verification workspaces place config at <root>/configs/*.json
        repo = (
            cfg_path.parent.parent
            if cfg_path.parent.name == "configs"
            else find_repo_root(cfg_path)
        )
        cfg = load_m3_corrected_config(path=cfg_path, repo_root=repo)
    else:
        repo = find_repo_root(Path(__file__).resolve())
        cfg = load_m3_corrected_config(repo_root=repo)

    try:
        if args.compare_historical_only:
            orig_vs = run_historical_comparison(cfg)
            out_path = cfg.artifacts_dir / "original_vs_corrected.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(orig_vs, indent=2, default=str), encoding="utf-8"
            )
            print(
                json.dumps(
                    {
                        "status": "complete",
                        "mode": "historical_comparison_only",
                        "artifacts": str(out_path),
                        "landmarks": sorted(orig_vs.keys()),
                    },
                    indent=2,
                )
            )
            return 0

        result = run_m3_corrected(
            cfg, compare_historical=bool(args.compare_historical)
        )
        print(json.dumps(_compact_canonical(result), indent=2, default=str))
        return 0
    except HistoricalArtifactsMissing as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
