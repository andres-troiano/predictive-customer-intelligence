"""Risk stratification: capture and lift at targeting fractions."""

from __future__ import annotations

from typing import Any

import numpy as np


def capture_lift_at_fractions(
    predicted_risk: np.ndarray,
    observed_churn: np.ndarray,
    fractions: list[float],
) -> list[dict[str, Any]]:
    """Target highest-risk customers; fractional allocation within tied scores.

    Within a tied prediction group that straddles the budget boundary, allocate
    the expected share of churn events proportional to the remaining budget
    (expected random allocation within ties). Outcomes are never used to break ties.
    """
    risk = np.asarray(predicted_risk, dtype=float)
    churn = np.asarray(observed_churn, dtype=float)
    n = len(risk)
    total_events = float(np.sum(churn))
    overall_rate = total_events / n if n else float("nan")
    # Sort descending by risk; stable for ties
    order = np.argsort(-risk, kind="mergesort")
    risk_sorted = risk[order]
    churn_sorted = churn[order]

    rows: list[dict[str, Any]] = []
    for q in fractions:
        budget = q * n
        captured = 0.0
        targeted = 0.0
        i = 0
        while i < n and targeted < budget - 1e-12:
            # Tied block
            j = i + 1
            while j < n and risk_sorted[j] == risk_sorted[i]:
                j += 1
            block_size = j - i
            block_events = float(np.sum(churn_sorted[i:j]))
            remaining = budget - targeted
            take = min(block_size, remaining)
            frac = take / block_size
            captured += frac * block_events
            targeted += take
            i = j
        target_rate = captured / targeted if targeted > 0 else float("nan")
        capture = captured / total_events if total_events > 0 else float("nan")
        lift = target_rate / overall_rate if overall_rate > 0 else float("nan")
        rows.append(
            {
                "fraction": float(q),
                "n_targeted": float(targeted),
                "observed_churn_events": float(captured),
                "targeted_churn_rate": float(target_rate),
                "capture": float(capture),
                "lift": float(lift),
                "overall_churn_rate": float(overall_rate),
                "total_churn_events": float(total_events),
            }
        )
    return rows


def random_targeting_reference(fractions: list[float]) -> list[dict[str, Any]]:
    return [
        {
            "fraction": float(q),
            "capture": float(q),
            "lift": 1.0,
            "note": "expected_random_targeting",
        }
        for q in fractions
    ]


def cumulative_gains_curve(
    predicted_risk: np.ndarray,
    observed_churn: np.ndarray,
    *,
    n_points: int = 101,
) -> dict[str, list[float]]:
    """Capture vs population fraction for plotting (fractional ties)."""
    fractions = [i / (n_points - 1) for i in range(n_points)]
    # Reuse capture logic at many points (includes q=0)
    risk = np.asarray(predicted_risk, dtype=float)
    churn = np.asarray(observed_churn, dtype=float)
    n = len(risk)
    total_events = float(np.sum(churn))
    order = np.argsort(-risk, kind="mergesort")
    risk_sorted = risk[order]
    churn_sorted = churn[order]
    # Prefixed event counts with fractional expansion via unique blocks
    xs = [0.0]
    ys = [0.0]
    targeted = 0.0
    captured = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and risk_sorted[j] == risk_sorted[i]:
            j += 1
        block_size = j - i
        block_events = float(np.sum(churn_sorted[i:j]))
        # Add points for each customer in block with equal event share
        for k in range(block_size):
            targeted += 1.0
            captured += block_events / block_size
            xs.append(targeted / n)
            ys.append(captured / total_events if total_events > 0 else 0.0)
        i = j
    # Interpolate requested fractions
    x_arr = np.asarray(xs)
    y_arr = np.asarray(ys)
    out_x = []
    out_y = []
    for q in fractions:
        out_x.append(float(q))
        out_y.append(float(np.interp(q, x_arr, y_arr)))
    return {"population_fraction": out_x, "capture": out_y}
