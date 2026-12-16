"""Investigate large identical/near-identical H150 prediction blocks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from customer_intelligence.m3c.calibration import equal_frequency_groups


ALLOWLIST = [
    "remaining_entitlement_days",
    "observable_plan_days",
    "observable_plan_list_price",
    "observable_is_auto_renew",
    "observable_plan_ambiguous",
    "cum_observed_payment_amount_ntd",
    "n_observed_payments",
    "n_observed_transactions",
    "last_eligible_payment_amount_ntd",
    "mean_eligible_payment_amount_ntd",
    "days_since_last_payment",
    "days_since_last_transaction",
    "n_cancel_events_observed",
    "n_renewal_like_events_observed",
    "had_observable_plan_change",
    "registration_to_acquisition_days",
]


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ALLOWLIST if c in df.columns]
    return df[cols].copy()


def _n_distinct_rows(frame: pd.DataFrame) -> int:
    if frame.empty:
        return 0
    # hash rows without identifiers
    return int(frame.astype(str).drop_duplicates().shape[0])


def analyze_prediction_ties(
    val_customers: pd.DataFrame,
    survival_h150: np.ndarray,
    *,
    target_groups: list[int],
    n_bins: int = 10,
    train_customers: pd.DataFrame | None = None,
    y_h150: np.ndarray | None = None,
    train_y_h150: np.ndarray | None = None,
) -> dict[str, Any]:
    groups = equal_frequency_groups(survival_h150, n_bins=n_bins)
    out = {"groups": {}}
    raw = _feature_frame(val_customers)
    for gi in target_groups:
        if gi >= len(groups):
            continue
        idxs = groups[gi]
        s = survival_h150[idxs]
        sub = val_customers.iloc[idxs]
        feats = raw.iloc[idxs]
        # transformed proxy: after filling NA as string already in distinct; also round numerics lightly for "transformed"
        # Use exact allowlist values as "raw"; for transformed, replace NA with sentinel and cast bools
        feats_t = feats.copy()
        for c in feats_t.columns:
            if pd.api.types.is_numeric_dtype(feats_t[c]):
                feats_t[c] = pd.to_numeric(feats_t[c], errors="coerce")
        r = pd.to_numeric(sub["remaining_entitlement_days"], errors="coerce")
        feat_str = feats.astype(str)
        vc = feat_str.value_counts(dropna=False).head(8)
        top_patterns = []
        for pattern, cnt in vc.items():
            if not isinstance(pattern, tuple):
                pattern = (pattern,)
            top_patterns.append(
                {"n": int(cnt), "share": float(cnt / len(idxs)), **dict(zip(feats.columns, pattern))}
            )
        train_support = []
        if train_customers is not None and len(vc) > 0:
            tr = _feature_frame(train_customers).astype(str)
            for pattern, cnt in list(vc.items())[:3]:
                if not isinstance(pattern, tuple):
                    pattern = (pattern,)
                val_match = np.ones(len(idxs), dtype=bool)
                mask = np.ones(len(tr), dtype=bool)
                for col, val in zip(feats.columns, pattern):
                    val_match &= feat_str[col].to_numpy() == str(val)
                    mask &= tr[col].to_numpy() == str(val)
                n_train = int(mask.sum())
                entry = {
                    "n_validation": int(cnt),
                    "n_train": n_train,
                    "pattern": dict(zip(feats.columns, pattern)),
                }
                if y_h150 is not None and val_match.any():
                    entry["val_obs_survival"] = float(np.mean(y_h150[idxs][val_match]))
                    entry["val_mean_pred"] = float(np.mean(s[val_match]))
                if train_y_h150 is not None and n_train > 0:
                    entry["train_obs_survival"] = float(np.mean(train_y_h150[mask]))
                train_support.append(entry)

        out["groups"][str(gi)] = {
            "n": int(len(idxs)),
            "pred_min": float(np.min(s)),
            "pred_max": float(np.max(s)),
            "pred_range": float(np.max(s) - np.min(s)),
            "n_distinct_predictions_full_precision": int(len(np.unique(s))),
            "n_distinct_raw_feature_vectors": _n_distinct_rows(feats),
            "n_distinct_numeric_filled_feature_vectors": _n_distinct_rows(feats_t.fillna(-999999)),
            "remaining_entitlement_days": {
                "mean": float(np.nanmean(r)),
                "median": float(np.nanmedian(r)),
                "min": float(np.nanmin(r)),
                "max": float(np.nanmax(r)),
                "n_distinct": int(pd.Series(r).nunique(dropna=False)),
                "value_counts_top": {
                    str(k): int(v) for k, v in pd.Series(r).value_counts(dropna=False).head(8).items()
                },
            },
            "observable_plan_days_top": {
                str(k): int(v)
                for k, v in pd.to_numeric(sub["observable_plan_days"], errors="coerce")
                .value_counts(dropna=False)
                .head(5)
                .items()
            },
            "auto_renew_top": {
                str(k): int(v)
                for k, v in pd.to_numeric(sub["observable_is_auto_renew"], errors="coerce")
                .value_counts(dropna=False)
                .head(5)
                .items()
            },
            "n_observed_payments_summary": {
                "mean": float(pd.to_numeric(sub["n_observed_payments"], errors="coerce").mean()),
                "median": float(pd.to_numeric(sub["n_observed_payments"], errors="coerce").median()),
            },
            "n_observed_transactions_summary": {
                "mean": float(pd.to_numeric(sub["n_observed_transactions"], errors="coerce").mean()),
                "median": float(pd.to_numeric(sub["n_observed_transactions"], errors="coerce").median()),
            },
            "n_cancel_events_observed_top": {
                str(k): int(v)
                for k, v in pd.to_numeric(sub["n_cancel_events_observed"], errors="coerce")
                .value_counts(dropna=False)
                .head(5)
                .items()
            },
            "n_renewal_like_events_observed_top": {
                str(k): int(v)
                for k, v in pd.to_numeric(sub["n_renewal_like_events_observed"], errors="coerce")
                .value_counts(dropna=False)
                .head(5)
                .items()
            },
            "top_feature_patterns": top_patterns,
            "train_support_for_top_patterns": train_support,
            "mean_predicted": float(np.mean(s)),
            "observed_survival": float(np.mean(y_h150[idxs])) if y_h150 is not None else None,
        }
    return out
