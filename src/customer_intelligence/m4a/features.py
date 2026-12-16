"""Point-in-time feature availability diagnostics (descriptive; no allowlist freeze)."""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from customer_intelligence.m4a.config import M4AConfig

CANDIDATE_FEATURES: list[dict[str, str]] = [
    {"name": "remaining_entitlement_days", "dtype": "numeric"},
    {"name": "observable_plan_days", "dtype": "categorical"},
    {"name": "observable_plan_list_price", "dtype": "numeric"},
    {"name": "observable_is_auto_renew", "dtype": "categorical"},
    {"name": "last_eligible_payment_amount_ntd", "dtype": "numeric"},
    {"name": "mean_eligible_payment_amount_ntd", "dtype": "numeric"},
    {"name": "cum_observed_payment_amount_ntd", "dtype": "numeric"},
    {"name": "n_observed_payments", "dtype": "numeric"},
    {"name": "days_since_last_payment", "dtype": "numeric"},
    {"name": "days_since_last_transaction", "dtype": "numeric"},
    {"name": "n_cancel_events_observed", "dtype": "numeric"},
    {"name": "n_renewal_like_events_observed", "dtype": "numeric"},
    {"name": "landmark_lifecycle_state", "dtype": "categorical"},
    {"name": "observable_plan_ambiguous", "dtype": "boolean"},
    {"name": "had_observable_plan_change", "dtype": "boolean"},
]


def run_feature_availability(con: duckdb.DuckDBPyConnection, cfg: M4AConfig) -> dict[str, Any]:
    cols = ", ".join(f["name"] for f in CANDIDATE_FEATURES)
    df = con.execute(
        f"""
        SELECT
          temporal_partition,
          landmark_days,
          landmark_lifecycle_state,
          {cols}
        FROM analysis.dev_landmarks
        """
    ).df()

    by_cell: list[dict[str, Any]] = []
    for partition in cfg.development_partitions:
        for landmark in cfg.landmarks_days:
            sub = df[(df["temporal_partition"] == partition) & (df["landmark_days"] == landmark)]
            feats: dict[str, Any] = {}
            for spec in CANDIDATE_FEATURES:
                name = spec["name"]
                s = sub[name]
                n = len(s)
                n_miss = int(s.isna().sum())
                entry: dict[str, Any] = {
                    "dtype": spec["dtype"],
                    "n": n,
                    "n_missing": n_miss,
                    "frac_missing": (n_miss / n) if n else None,
                    "n_distinct": int(s.nunique(dropna=True)),
                }
                # Missingness by lifecycle state
                by_state = []
                for state, g in sub.groupby("landmark_lifecycle_state"):
                    gs = g[name]
                    by_state.append(
                        {
                            "state": str(state),
                            "n": int(len(gs)),
                            "frac_missing": float(gs.isna().mean()) if len(gs) else None,
                        }
                    )
                entry["missingness_by_lifecycle_state"] = by_state
                # Structural note
                if name == "remaining_entitlement_days":
                    entry["structural_missingness_note"] = (
                        "Null when not observably active in acquisition episode; "
                        "must not be imputed as zero remaining entitlement."
                    )
                elif name.startswith("observable_plan"):
                    entry["structural_missingness_note"] = (
                        "Primarily defined for active first-episode customers; "
                        "null under same-day plan ambiguity or missing updates."
                    )
                feats[name] = entry
            by_cell.append(
                {
                    "temporal_partition": partition,
                    "landmark_days": landmark,
                    "n_customers": int(len(sub)),
                    "features": feats,
                }
            )

    # Confirm lifecycle state is prefix-derived (documentation cross-check)
    lifecycle_state_contract = {
        "field": "landmark_lifecycle_state",
        "source": "M1.C prefix reconstruct + observable_state_at",
        "point_in_time": True,
        "suitable_as_candidate_predictor": (
            "Yes as a contemporaneous state indicator; still requires owner approval "
            "before inclusion in any M4 feature allowlist."
        ),
        "reference": "src/customer_intelligence/landmarks/features.py FEATURE_CATALOG",
    }

    return {
        "candidate_features": CANDIDATE_FEATURES,
        "cells": by_cell,
        "lifecycle_state_contract": lifecycle_state_contract,
        "note": "No predictive feature allowlist is frozen in M4.A.",
    }
