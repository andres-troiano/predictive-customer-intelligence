"""Coefficient interpretation for selected Logistic Full models."""

from __future__ import annotations

from typing import Any

import numpy as np

from customer_intelligence.m3c.data import LandmarkBundle


def _is_temporal_feature(name: str) -> bool:
    return name.startswith("residual_day__") or name in {
        "r_known",
        "remaining_entitlement_days",
        "day_before_entitlement_end",
        "day_equals_entitlement_end",
        "day_after_entitlement_end",
    }


def interpret_full_model(bundle: LandmarkBundle) -> dict[str, Any]:
    blob = bundle.models["full"]
    model = blob["model"]
    names = list(blob["feature_names"])
    coef = np.asarray(model.coef_, dtype=float).ravel()
    intercept = float(model.intercept_[0])

    non_temporal = [(n, float(c)) for n, c in zip(names, coef) if not _is_temporal_feature(n)]
    temporal = [(n, float(c)) for n, c in zip(names, coef) if _is_temporal_feature(n)]
    non_temporal_sorted = sorted(non_temporal, key=lambda x: x[1])
    temporal_sorted = sorted(temporal, key=lambda x: x[1])

    def pack(items: list[tuple[str, float]], k: int = 10) -> dict[str, Any]:
        return {
            "most_negative": [
                {"feature": n, "coef": c, "odds_ratio": float(np.exp(c))}
                for n, c in items[:k]
            ],
            "most_positive": [
                {"feature": n, "coef": c, "odds_ratio": float(np.exp(c))}
                for n, c in reversed(items[-k:])
            ],
        }

    # Temporal pattern summary (excluding residual-day dummies for readability)
    entitlement_terms = {
        n: c
        for n, c in temporal
        if not n.startswith("residual_day__")
    }
    day_dummies = [(n, c) for n, c in temporal if n.startswith("residual_day__")]
    # Largest magnitude residual-day effects
    day_by_mag = sorted(day_dummies, key=lambda x: abs(x[1]), reverse=True)[:8]

    return {
        "landmark_days": bundle.landmark_days,
        "C": float(blob["C"]),
        "intercept": intercept,
        "intercept_odds": float(np.exp(intercept)),
        "n_features": len(names),
        "encoding_notes": {
            "residual_day_reference": "day 0 (dropped one-hot)",
            "numeric_scaling": "train mean/std; coefficients are per 1 SD for scaled numerics",
            "plan_days": "sparse one-hot vs omitted reference level among train categories",
            "regularization": "L2; magnitudes are shrunk and not causal",
        },
        "non_temporal": pack(non_temporal_sorted),
        "entitlement_timing_coefficients": entitlement_terms,
        "largest_abs_residual_day_coefficients": [
            {"feature": n, "coef": c, "odds_ratio": float(np.exp(c))} for n, c in day_by_mag
        ],
    }
