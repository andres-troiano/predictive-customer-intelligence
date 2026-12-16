"""Compare original vs corrected H150 survival on fixed historical tied patterns."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m3_numerical_review.ties import ALLOWLIST


def _match_pattern_mask(df: pd.DataFrame, pattern: dict[str, Any]) -> np.ndarray:
    mask = np.ones(len(df), dtype=bool)
    for col, val in pattern.items():
        if col not in df.columns:
            continue
        mask &= df[col].astype(str).to_numpy() == str(val)
    return mask


def compare_fixed_feature_patterns(
    val_customers: pd.DataFrame,
    y_h150: np.ndarray,
    survival_original: np.ndarray,
    survival_corrected: np.ndarray,
    patterns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate fixed allowlist patterns (membership by features, not recalibrated bins)."""
    feats = val_customers[[c for c in ALLOWLIST if c in val_customers.columns]].copy()
    out: list[dict[str, Any]] = []
    for spec in patterns:
        label = spec["label"]
        pattern = spec["pattern"]
        m = _match_pattern_mask(feats, pattern)
        n = int(m.sum())
        if n == 0:
            out.append({"label": label, "n": 0, "pattern": pattern, "note": "no_matches"})
            continue
        obs = float(np.mean(y_h150[m]))
        pred_o = float(np.mean(survival_original[m]))
        pred_c = float(np.mean(survival_corrected[m]))
        out.append(
            {
                "label": label,
                "n": n,
                "pattern": pattern,
                "observed_survival": obs,
                "original_mean_pred": pred_o,
                "corrected_mean_pred": pred_c,
                "original_signed_gap_pp": (pred_o - obs) * 100.0,
                "corrected_signed_gap_pp": (pred_c - obs) * 100.0,
                "mean_abs_pred_change": float(np.mean(np.abs(survival_corrected[m] - survival_original[m]))),
                "n_distinct_corrected_preds": int(np.unique(np.round(survival_corrected[m], 12)).size),
            }
        )
    return out


def _std_plan30_auto(**overrides: Any) -> dict[str, Any]:
    base = {
        "observable_plan_days": "30.0",
        "observable_plan_list_price": "99.0",
        "observable_is_auto_renew": "1.0",
        "observable_plan_ambiguous": "False",
        "last_eligible_payment_amount_ntd": "99",
        "mean_eligible_payment_amount_ntd": "99.0",
        "n_cancel_events_observed": "0",
        "had_observable_plan_change": "False",
        "registration_to_acquisition_days": "0",
    }
    base.update(overrides)
    return base


# Historical patterns from M3.C diagnostic / numerical-review ties (fixed memberships).
HISTORICAL_PATTERNS: dict[str, list[dict[str, Any]]] = {
    "L30_full": [
        {
            "label": "L30_full_tied_r1_underpredict_survival",
            "pattern": _std_plan30_auto(
                remaining_entitlement_days="1.0",
                cum_observed_payment_amount_ntd="99",
                n_observed_payments="1",
                n_observed_transactions="1",
                days_since_last_payment="30",
                days_since_last_transaction="30",
                n_renewal_like_events_observed="0",
            ),
        },
        {
            "label": "L30_full_atom_r3_overpredict_survival",
            "pattern": _std_plan30_auto(
                remaining_entitlement_days="3.0",
                cum_observed_payment_amount_ntd="99",
                n_observed_payments="1",
                n_observed_transactions="1",
                days_since_last_payment="30",
                days_since_last_transaction="30",
                n_renewal_like_events_observed="0",
            ),
        },
        {
            "label": "L30_full_tied_r31_underpredict_survival",
            "pattern": _std_plan30_auto(
                remaining_entitlement_days="31.0",
                cum_observed_payment_amount_ntd="198",
                n_observed_payments="2",
                n_observed_transactions="2",
                days_since_last_payment="0",
                days_since_last_transaction="0",
                n_renewal_like_events_observed="1",
            ),
        },
    ],
    "L60_full": [
        {
            "label": "L60_full_atom_r1_overpredict_survival",
            "pattern": _std_plan30_auto(
                remaining_entitlement_days="1.0",
                cum_observed_payment_amount_ntd="198",
                n_observed_payments="2",
                n_observed_transactions="2",
                days_since_last_payment="28",
                days_since_last_transaction="28",
                n_renewal_like_events_observed="1",
            ),
        },
        {
            "label": "L60_full_tied_r2_underpredict_survival",
            "pattern": _std_plan30_auto(
                remaining_entitlement_days="2.0",
                cum_observed_payment_amount_ntd="198",
                n_observed_payments="2",
                n_observed_transactions="2",
                days_since_last_payment="29",
                days_since_last_transaction="29",
                n_renewal_like_events_observed="1",
            ),
        },
        {
            "label": "L60_full_tied_r1_d30_underpredict_survival",
            "pattern": _std_plan30_auto(
                remaining_entitlement_days="1.0",
                cum_observed_payment_amount_ntd="198",
                n_observed_payments="2",
                n_observed_transactions="2",
                days_since_last_payment="30",
                days_since_last_transaction="30",
                n_renewal_like_events_observed="1",
            ),
        },
    ],
}
