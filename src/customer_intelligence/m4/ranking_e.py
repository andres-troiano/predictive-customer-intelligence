"""Value Capture and ranking diagnostics for remaining monetary value."""

from __future__ import annotations

from typing import Any

import numpy as np


def value_capture_at_fraction(
    y: np.ndarray,
    pred: np.ndarray,
    *,
    fraction: float,
    ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Capture of actual Y by top ``fraction`` ranked by prediction.

    Ties at the budget boundary receive fractional allocation independent of Y.
    Within a tied prediction atom, remaining budget is split equally across the
    atom (outcome-independent). Ordering among distinct scores is by predicted
    value descending; for identical scores, optional id ascending for stability.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(pred, dtype=float)
    n = len(y)
    if n == 0:
        return {"fraction": fraction, "capture": None, "lift": None, "n": 0}
    total = float(np.sum(y))
    if total == 0.0:
        return {"fraction": fraction, "capture": None, "lift": None, "n": n, "zero_total": True}

    if ids is None:
        ids = np.arange(n)
    # Rank: prediction desc, then id asc (stable, outcome-independent)
    order = np.lexsort((np.asarray(ids), -p))
    y_o = y[order]
    p_o = p[order]
    budget = fraction * n
    captured = 0.0
    i = 0
    while i < n and budget > 1e-15:
        # Tied atom of identical predictions
        j = i + 1
        while j < n and p_o[j] == p_o[i]:
            j += 1
        atom_n = j - i
        if budget >= atom_n:
            captured += float(np.sum(y_o[i:j]))
            budget -= atom_n
        else:
            # Fractional allocation across the tied atom
            weight = budget / atom_n
            captured += weight * float(np.sum(y_o[i:j]))
            budget = 0.0
        i = j

    capture = captured / total
    return {
        "fraction": float(fraction),
        "capture": float(capture),
        "lift": float(capture / fraction) if fraction > 0 else None,
        "n": n,
        "total_actual": total,
        "captured_actual": float(captured),
    }


def capture_curve(
    y: np.ndarray,
    pred: np.ndarray,
    fractions: list[float],
    *,
    ids: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    return [value_capture_at_fraction(y, pred, fraction=f, ids=ids) for f in fractions]


def perfect_ranking_capture(y: np.ndarray, fraction: float, ids: np.ndarray | None = None) -> dict[str, Any]:
    """Retrospective upper reference: rank by actual Y (then id)."""
    return value_capture_at_fraction(y, y, fraction=fraction, ids=ids)


def random_ranking_capture(fraction: float) -> dict[str, Any]:
    return {"fraction": fraction, "capture": fraction, "lift": 1.0, "note": "expected under random ranking"}
