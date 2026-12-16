"""M5.A — final protocol verification and development-population refit."""

from __future__ import annotations

__all__ = ["run_m5_a"]


def run_m5_a(*args, **kwargs):
    from customer_intelligence.m5.pipeline import run_m5_a as _run

    return _run(*args, **kwargs)
