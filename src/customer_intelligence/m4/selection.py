"""Deterministic model selection with numerical tie-breaking."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def tied_to_minimum(rmses: list[float], *, rtol: float, atol: float) -> list[int]:
    if not rmses:
        raise ValueError("empty rmse list")
    best = float(np.min(rmses))
    return [i for i, r in enumerate(rmses) if np.isclose(float(r), best, rtol=rtol, atol=atol)]


def select_ridge_index(candidates: list[dict[str, Any]], *, rtol: float, atol: float) -> int:
    rmses = [float(c["projected_validation_rmse"]) for c in candidates]
    tied = tied_to_minimum(rmses, rtol=rtol, atol=atol)
    # Prefer larger lambda
    best_i = max(tied, key=lambda i: float(candidates[i]["lambda"]))
    return int(best_i)


def select_gb_index(candidates: list[dict[str, Any]], *, rtol: float, atol: float) -> int:
    rmses = [float(c["projected_validation_rmse"]) for c in candidates]
    tied = tied_to_minimum(rmses, rtol=rtol, atol=atol)

    def key(i: int) -> tuple:
        c = candidates[i]
        return (
            int(c["max_leaf_nodes"]),
            -int(c["min_samples_leaf"]),
            -float(c["l2_regularization"]),
            int(c["max_iter"]),
        )

    best_i = min(tied, key=key)
    return int(best_i)


def assert_selection_fn(fn: Callable[..., int]) -> None:
    """Placeholder for import clarity in tests."""
    assert callable(fn)
