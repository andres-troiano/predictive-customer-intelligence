"""M4 predictor allowlist and deterministic derived indicators."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Exact 17 base columns (M4.B §4.1.1).
BASE_FEATURE_SPECS: list[dict[str, str]] = [
    {"name": "registration_to_acquisition_days", "semantic_type": "numeric"},
    {"name": "cum_observed_payment_amount_ntd", "semantic_type": "numeric"},
    {"name": "n_observed_payments", "semantic_type": "numeric"},
    {"name": "n_observed_transactions", "semantic_type": "numeric"},
    {"name": "last_eligible_payment_amount_ntd", "semantic_type": "numeric"},
    {"name": "mean_eligible_payment_amount_ntd", "semantic_type": "numeric"},
    {"name": "days_since_last_payment", "semantic_type": "numeric"},
    {"name": "days_since_last_transaction", "semantic_type": "numeric"},
    {"name": "observable_plan_days", "semantic_type": "categorical"},
    {"name": "observable_plan_list_price", "semantic_type": "numeric"},
    {"name": "observable_is_auto_renew", "semantic_type": "categorical"},
    {"name": "observable_plan_ambiguous", "semantic_type": "boolean"},
    {"name": "n_cancel_events_observed", "semantic_type": "numeric"},
    {"name": "n_renewal_like_events_observed", "semantic_type": "numeric"},
    {"name": "had_observable_plan_change", "semantic_type": "boolean"},
    {"name": "remaining_entitlement_days", "semantic_type": "numeric"},
    {"name": "landmark_lifecycle_state", "semantic_type": "categorical"},
]

DERIVED_FEATURE_SPECS: list[dict[str, str]] = [
    {
        "name": "expire_equals_landmark",
        "semantic_type": "ternary",
        "definition": "1[remaining_entitlement_days == 0]; null if r null",
    },
    {
        "name": "entitlement_covers_h180",
        "semantic_type": "ternary",
        "definition": "1[remaining_entitlement_days >= 180 - landmark_days]; null if r null",
    },
    {
        "name": "observable_plan_is_30",
        "semantic_type": "ternary",
        "definition": "1[observable_plan_days == 30]; null if plan days null",
    },
]

BASE_FEATURE_NAMES = [s["name"] for s in BASE_FEATURE_SPECS]
DERIVED_FEATURE_NAMES = [s["name"] for s in DERIVED_FEATURE_SPECS]
ALL_PREDICTOR_NAMES = BASE_FEATURE_NAMES + DERIVED_FEATURE_NAMES

# Ridge drops observable_plan_is_30 (deterministic linear function of plan-day one-hots).
RIDGE_PREDICTOR_NAMES = [n for n in ALL_PREDICTOR_NAMES if n != "observable_plan_is_30"]
GB_PREDICTOR_NAMES = list(ALL_PREDICTOR_NAMES)

NUMERIC_FEATURES = [
    s["name"] for s in BASE_FEATURE_SPECS if s["semantic_type"] == "numeric"
]
CATEGORICAL_FEATURES = [
    s["name"] for s in BASE_FEATURE_SPECS if s["semantic_type"] == "categorical"
]
BOOLEAN_FEATURES = [
    s["name"] for s in BASE_FEATURE_SPECS if s["semantic_type"] == "boolean"
]
TERNARY_FEATURES = [s["name"] for s in DERIVED_FEATURE_SPECS]

EXCLUDED_FROM_PREDICTORS = [
    "msno",
    "acquisition_date",
    "acquisition_month",
    "temporal_partition",
    "monetary_label_mature",
    "monetary_label_available_at_initial_fit",
    "survival_risk_set_eligible",
    "structured_comparator_eligible",
    "remaining_payments_ntd",
    "observed_payments_ntd",
    "total_h180_payments_ntd",
    "n_historical_episodes_before_acquisition",
    "prefix_n_same_day_multi_event_days",
    "prefix_n_ignored_invalid_events",
    "prefix_acquisition_anchor_unresolved",
]


def add_derived_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append H180 domain indicators; preserve structural undefinedness."""
    out = df.copy()
    r = pd.to_numeric(out["remaining_entitlement_days"], errors="coerce")
    L = pd.to_numeric(out["landmark_days"], errors="coerce")
    plan = pd.to_numeric(out["observable_plan_days"], errors="coerce")

    expire = pd.Series(np.nan, index=out.index, dtype=float)
    known_r = r.notna()
    expire.loc[known_r] = (r.loc[known_r] == 0).astype(float)
    out["expire_equals_landmark"] = expire

    covers = pd.Series(np.nan, index=out.index, dtype=float)
    covers.loc[known_r] = (r.loc[known_r] >= (180 - L.loc[known_r])).astype(float)
    out["entitlement_covers_h180"] = covers

    covers150 = pd.Series(np.nan, index=out.index, dtype=float)
    covers150.loc[known_r] = (r.loc[known_r] >= (150 - L.loc[known_r])).astype(float)
    out["entitlement_covers_h150"] = covers150

    plan30 = pd.Series(np.nan, index=out.index, dtype=float)
    known_p = plan.notna()
    plan30.loc[known_p] = (plan.loc[known_p] == 30).astype(float)
    out["observable_plan_is_30"] = plan30
    return out


# H150 auxiliary model: replace H180 coverage with H150 coverage.
GB_PREDICTOR_NAMES_H150 = [
    n if n != "entitlement_covers_h180" else "entitlement_covers_h150"
    for n in GB_PREDICTOR_NAMES
]
TERNARY_FEATURES_H150 = [
    n if n != "entitlement_covers_h180" else "entitlement_covers_h150"
    for n in TERNARY_FEATURES
]


def feature_inventory_frame(df: pd.DataFrame, *, partition: str, landmark: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in BASE_FEATURE_SPECS + DERIVED_FEATURE_SPECS:
        name = spec["name"]
        s = df[name]
        rows.append(
            {
                "source_name": name,
                "semantic_type": spec["semantic_type"],
                "derived_definition": spec.get("definition"),
                "partition": partition,
                "landmark_days": landmark,
                "n": int(len(s)),
                "n_missing": int(s.isna().sum()),
                "frac_missing": float(s.isna().mean()) if len(s) else None,
                "n_distinct": int(s.nunique(dropna=True)),
                "in_ridge_design": name in RIDGE_PREDICTOR_NAMES,
                "in_gb_design": name in GB_PREDICTOR_NAMES,
            }
        )
    return rows
