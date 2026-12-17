#!/usr/bin/env python3
"""Export allowlisted M5 aggregates and render public documentation figures.

Usage:
  render_public_figures.py --stage export
  render_public_figures.py --stage render
  render_public_figures.py --stage all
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
    ap.add_argument(
        "--stage",
        choices=["export", "render", "all"],
        default="all",
        help="export: write figure_data.json; render: PNG/SVG from JSON; all: both",
    )
    ap.add_argument(
        "--figure-data",
        type=Path,
        default=None,
        help="Path to figure_data.json (default: artifacts/public_figures/figure_data.json)",
    )
    ap.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Output directory for rendered images (default: docs/figures)",
    )
    args = ap.parse_args(argv)

    from customer_intelligence.m0.config import find_repo_root
    from customer_intelligence.public_figures.export_aggregates import export_public_figure_data
    from customer_intelligence.public_figures.render import load_figure_data, render_all_figures

    repo = find_repo_root(Path(__file__).resolve())
    figure_data_path = args.figure_data or (
        repo / "artifacts" / "public_figures" / "figure_data.json"
    )
    figures_dir = args.figures_dir or (repo / "docs" / "figures")

    summary: dict[str, object] = {"stage": args.stage}
    ok = True

    if args.stage in ("export", "all"):
        summary["export"] = export_public_figure_data(
            repo,
            figure_data_path=figure_data_path,
        )

    if args.stage in ("render", "all"):
        if not figure_data_path.is_file():
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"missing figure data: {figure_data_path}",
                    },
                    indent=2,
                )
            )
            return 1
        data = load_figure_data(figure_data_path)
        summary["render"] = render_all_figures(data, figures_dir)

    summary["ok"] = ok
    print(json.dumps(summary, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())