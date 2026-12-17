"""Minimal argparse helpers for repository entry-point scripts.

These helpers exist so ``--help`` / ``-h`` and unknown arguments are handled
*before* scientific imports, data access, or artifact writes. They are not a
general-purpose CLI framework.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def make_parser(*, description: str) -> argparse.ArgumentParser:
    """Return a parser with long-option abbreviation disabled."""
    return argparse.ArgumentParser(
        description=description,
        allow_abbrev=False,
    )


def parse_no_args(
    *,
    description: str,
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse a no-argument entry point (help / reject unknowns only)."""
    return make_parser(description=description).parse_args(argv)
