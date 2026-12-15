"""Predictor allowlist and temporal feature helpers for M3.A."""

from __future__ import annotations

from typing import Any


def temporal_entitlement_indicators(
    residual_day: int, remaining_entitlement_days: float | int | None
) -> dict[str, Any]:
    """Expose d vs r indicators; preserve unknown r as null indicators."""
    d = int(residual_day)
    if remaining_entitlement_days is None:
        return {
            "residual_day": d,
            "remaining_entitlement_days": None,
            "day_before_entitlement_end": None,
            "day_equals_entitlement_end": None,
            "day_after_entitlement_end": None,
        }
    r = int(remaining_entitlement_days)
    return {
        "residual_day": d,
        "remaining_entitlement_days": r,
        "day_before_entitlement_end": int(d < r),
        "day_equals_entitlement_end": int(d == r),
        "day_after_entitlement_end": int(d > r),
    }


def predictor_catalog(allowlist: list[str]) -> dict[str, dict[str, str]]:
    """Document allowlisted M1.C columns used as candidate predictors."""
    notes = {
        "remaining_entitlement_days": (
            "Days from landmark to acquisition-episode expiration; expire on T => 0."
        ),
        "observable_plan_days": "Unambiguous plan length at T; null if ambiguous/missing.",
        "observable_plan_list_price": "List price paired with observable plan when unambiguous.",
        "observable_is_auto_renew": "Auto-renew flag when plan attributes unambiguous.",
        "observable_plan_ambiguous": "True when same-day plan conflict blocks assignment.",
        "cum_observed_payment_amount_ntd": "Cumulative eligible payments through T.",
        "n_observed_payments": "Count of eligible payments through T.",
        "n_observed_transactions": "Count of subscription events through T.",
        "last_eligible_payment_amount_ntd": "Latest eligible payment amount through T.",
        "mean_eligible_payment_amount_ntd": "Mean eligible payment amount through T.",
        "days_since_last_payment": "Landmark minus latest eligible payment date.",
        "days_since_last_transaction": "Landmark minus latest subscription event date.",
        "n_cancel_events_observed": "Cancel events through T.",
        "n_renewal_like_events_observed": "Non-cancel entitlement updates after acquisition through T.",
        "had_observable_plan_change": ">=2 distinct unambiguous plan_days through T.",
        "registration_to_acquisition_days": "Registration lag; known at acquisition.",
    }
    return {
        col: {
            "source": f"M1.C landmarks.{col}",
            "role": "candidate_predictor",
            "note": notes.get(col, ""),
            "missingness": "preserved; no imputation in M3.A",
        }
        for col in allowlist
    }
