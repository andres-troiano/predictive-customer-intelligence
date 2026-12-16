"""Monetary calibration diagnostics (grouping-dependent)."""

from __future__ import annotations

from typing import Any

import numpy as np


def monetary_equal_mass_calibration(
    y: np.ndarray,
    pred: np.ndarray,
    *,
    n_groups: int = 10,
) -> dict[str, Any]:
    """Approx. equal-mass groups by prediction; never split identical prediction atoms."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(pred, dtype=float)
    n = len(y)
    if n == 0:
        return {"n_groups": 0, "groups": [], "grouped_calibration_error": None}

    # Constant prediction → single group
    if np.unique(p).size == 1:
        groups = [
            {
                "group": 1,
                "n": n,
                "share": 1.0,
                "min_pred": float(p[0]),
                "max_pred": float(p[0]),
                "mean_predicted": float(p.mean()),
                "mean_actual": float(y.mean()),
                "mean_signed_error": float(np.mean(p - y)),
                "mean_abs_error": float(np.mean(np.abs(p - y))),
                "total_observed": float(np.sum(y)),
            }
        ]
        gce = abs(float(p.mean() - y.mean()))
        return {
            "n_groups": 1,
            "groups": groups,
            "grouped_calibration_error": gce,
            "grouped_calibration_error_normalized": gce / float(y.mean()) if y.mean() != 0 else None,
            "constant_prediction": True,
        }

    order = np.argsort(p, kind="mergesort")
    y_o = y[order]
    p_o = p[order]
    target = n / n_groups
    groups: list[dict[str, Any]] = []
    start = 0
    while start < n and len(groups) < n_groups:
        end = min(n, int(round((len(groups) + 1) * target)))
        end = max(end, start + 1)
        while end < n and p_o[end] == p_o[end - 1]:
            end += 1
        if len(groups) == n_groups - 1:
            end = n
        sl = slice(start, end)
        yy = y_o[sl]
        pp = p_o[sl]
        groups.append(
            {
                "group": len(groups) + 1,
                "n": int(end - start),
                "share": float((end - start) / n),
                "min_pred": float(pp.min()),
                "max_pred": float(pp.max()),
                "mean_predicted": float(pp.mean()),
                "mean_actual": float(yy.mean()),
                "mean_signed_error": float(np.mean(pp - yy)),
                "mean_abs_error": float(np.mean(np.abs(pp - yy))),
                "total_observed": float(np.sum(yy)),
            }
        )
        start = end

    gce = float(sum(g["share"] * abs(g["mean_predicted"] - g["mean_actual"]) for g in groups))
    mean_y = float(y.mean())
    return {
        "n_groups": len(groups),
        "groups": groups,
        "grouped_calibration_error": gce,
        "grouped_calibration_error_normalized": (gce / mean_y) if mean_y != 0 else None,
        "constant_prediction": False,
        "note": "Grouping-dependent calibration diagnostic; not a proper scoring rule",
    }
