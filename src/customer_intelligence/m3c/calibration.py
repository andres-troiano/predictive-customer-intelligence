"""Calibration-in-the-large, reliability diagrams, and ECE."""

from __future__ import annotations

from typing import Any

import numpy as np


def wilson_interval(k: int, n: int, *, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def calibration_in_the_large(
    predicted_survival: np.ndarray,
    observed_y: np.ndarray,
) -> dict[str, Any]:
    s = np.asarray(predicted_survival, dtype=float)
    y = np.asarray(observed_y, dtype=float)
    n = int(len(y))
    mean_pred = float(np.mean(s))
    obs_surv = float(np.mean(y))
    gap = mean_pred - obs_surv
    expected_churn = float(np.sum(1.0 - s))
    observed_churn = float(np.sum(1.0 - y))
    rel_err = (
        (expected_churn - observed_churn) / observed_churn
        if observed_churn > 0
        else float("nan")
    )
    return {
        "n": n,
        "mean_predicted_survival": mean_pred,
        "observed_survival": obs_surv,
        "signed_gap": gap,
        "signed_gap_pp": gap * 100.0,
        "abs_gap_pp": abs(gap) * 100.0,
        "expected_churn_count": expected_churn,
        "observed_churn_count": observed_churn,
        "signed_churn_count_diff": expected_churn - observed_churn,
        "relative_churn_count_error": rel_err,
    }


def equal_frequency_groups(
    predicted: np.ndarray,
    *,
    n_bins: int = 10,
) -> list[np.ndarray]:
    """Build equal-frequency groups; keep identical predictions together.

    Returns a list of index arrays (one per group), ordered by ascending mean prediction.
    """
    pred = np.asarray(predicted, dtype=float)
    n = len(pred)
    if n == 0:
        return []
    order = np.argsort(pred, kind="mergesort")
    pred_sorted = pred[order]
    # Unique prediction values with membership
    unique, inverse, counts = np.unique(pred_sorted, return_inverse=True, return_counts=True)
    # Target size per bin
    target = max(1, int(np.ceil(n / n_bins)))
    groups: list[list[int]] = []
    current: list[int] = []
    current_n = 0
    start = 0
    for u_idx, cnt in enumerate(counts):
        idxs = order[start : start + cnt].tolist()
        start += cnt
        # Always attach an entire tied block
        if current_n > 0 and current_n + cnt > target and len(groups) + 1 < n_bins:
            groups.append(current)
            current = idxs
            current_n = cnt
        else:
            current.extend(idxs)
            current_n += cnt
        # Start a new group after reaching target if more unique values remain
        remaining_unique = len(unique) - (u_idx + 1)
        remaining_slots = n_bins - len(groups) - 1
        if current_n >= target and remaining_unique > 0 and remaining_slots > 0:
            groups.append(current)
            current = []
            current_n = 0
    if current:
        groups.append(current)
    return [np.asarray(g, dtype=int) for g in groups]


def reliability_table(
    predicted_survival: np.ndarray,
    observed_y: np.ndarray,
    *,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    groups = equal_frequency_groups(predicted_survival, n_bins=n_bins)
    rows: list[dict[str, Any]] = []
    for g_idx, idxs in enumerate(groups):
        s = predicted_survival[idxs]
        y = observed_y[idxs]
        n = int(len(idxs))
        mean_pred = float(np.mean(s))
        obs = float(np.mean(y))
        k_surv = int(np.sum(y))
        lo, hi = wilson_interval(k_surv, n)
        rows.append(
            {
                "group": g_idx,
                "n": n,
                "pred_min": float(np.min(s)),
                "pred_max": float(np.max(s)),
                "mean_predicted_survival": mean_pred,
                "observed_survival": obs,
                "signed_gap": mean_pred - obs,
                "signed_gap_pp": (mean_pred - obs) * 100.0,
                "observed_churn_count": float(n - k_surv),
                "wilson_low": lo,
                "wilson_high": hi,
            }
        )
    return rows


def expected_calibration_error(reliability_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_n = sum(int(r["n"]) for r in reliability_rows)
    if total_n == 0:
        return {"ece": float("nan"), "max_abs_gap": float("nan"), "n_groups": 0, "n": 0}
    ece = sum(int(r["n"]) * abs(float(r["signed_gap"])) for r in reliability_rows) / total_n
    max_gap = max(abs(float(r["signed_gap"])) for r in reliability_rows)
    return {
        "ece": float(ece),
        "max_abs_gap": float(max_gap),
        "n_groups": len(reliability_rows),
        "n": int(total_n),
        "binning": "equal_frequency_preserving_ties",
    }
