"""Prespecified subgroup evaluation."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from customer_intelligence.m3b.evaluate import mean_daily_brier
from customer_intelligence.m3c.data import LandmarkBundle, MODEL_KEYS


def _auc(risk: np.ndarray, churn: np.ndarray) -> float | None:
    if len(np.unique(churn)) < 2:
        return None
    if np.allclose(risk, risk[0]):
        return 0.5
    return float(roc_auc_score(churn, risk))


def _subgroup_metrics(
    bundle: LandmarkBundle,
    mask: np.ndarray,
    *,
    min_n: int,
    min_events: int,
    min_nonevents: int,
) -> dict[str, Any]:
    idx = np.where(mask)[0]
    n = int(len(idx))
    if n == 0:
        return {"n": 0, "unstable": True, "reason": "empty"}
    Y = bundle.Y[idx]
    y_term = Y[:, -1]
    n_events = int(np.sum(1.0 - y_term))
    n_nonevents = n - n_events
    unstable = n < min_n or n_events < min_events or n_nonevents < min_nonevents
    reason = None
    if unstable:
        parts = []
        if n < min_n:
            parts.append("small_n")
        if n_events < min_events:
            parts.append("few_events")
        if n_nonevents < min_nonevents:
            parts.append("few_nonevents")
        reason = ",".join(parts)

    row: dict[str, Any] = {
        "n": n,
        "population_share": n / len(bundle.customers),
        "h150_observed_churn": float(np.mean(1.0 - y_term)),
        "h150_observed_survival": float(np.mean(y_term)),
        "unstable": unstable,
        "unstable_reason": reason,
        "n_events": n_events,
        "n_nonevents": n_nonevents,
        "models": {},
    }
    mdb = {}
    for key in MODEL_KEYS:
        S = bundle.survival[key][idx]
        s_term = S[:, -1]
        mdb[key] = mean_daily_brier(S, Y)
        gap = float(np.mean(s_term) - np.mean(y_term))
        brier = float(np.mean((s_term - y_term) ** 2))
        auc = _auc(1.0 - s_term, 1.0 - y_term)
        row["models"][key] = {
            "mean_predicted_h150_survival": float(np.mean(s_term)),
            "signed_gap_pp": gap * 100.0,
            "h150_brier": brier,
            "mean_daily_brier": mdb[key],
            "h150_roc_auc": auc,
        }
    row["paired_mdb_differences"] = {
        "temporal_minus_km": mdb["km"] - mdb["temporal"],
        "full_minus_km": mdb["km"] - mdb["full"],
        "full_minus_temporal": mdb["temporal"] - mdb["full"],
    }
    return row


def assign_subgroup_labels(bundle: LandmarkBundle) -> dict[str, pd.Series]:
    c = bundle.customers
    D = bundle.residual_max
    # A. Acquisition cohort
    acq = c["acquisition_month_label"].astype(str)
    # B. Plan duration
    plan = pd.to_numeric(c["observable_plan_days"], errors="coerce")
    amb = c["observable_plan_ambiguous"].fillna(False).astype(bool)
    plan_grp = np.where(
        amb | plan.isna(),
        "unknown_or_ambiguous",
        np.where(np.isclose(plan, 30.0), "plan_30", "other_known_plan"),
    )
    # C. Auto renew
    ar = pd.to_numeric(c["observable_is_auto_renew"], errors="coerce")
    ar_grp = np.where(
        ar.isna(),
        "unknown",
        np.where(np.isclose(ar, 1.0), "enabled", "disabled"),
    )
    # D. Entitlement timing
    r = pd.to_numeric(c["remaining_entitlement_days"], errors="coerce")
    r_grp = np.full(len(c), "unknown", dtype=object)
    known = r.notna()
    r_grp[known & (r == 0)] = "r_eq_0"
    r_grp[known & (r >= 1) & (r <= 30)] = "r_1_to_30"
    r_grp[known & (r >= 31) & (r <= D)] = "r_31_to_D"
    r_grp[known & (r > D)] = "r_gt_D"
    # E. Structured comparator
    struct = np.where(
        c["structured_comparator_eligible"].astype(bool),
        "structured_eligible",
        "remaining_survival_eligible",
    )
    return {
        "acquisition_cohort": acq,
        "plan_duration": pd.Series(plan_grp, index=c.index),
        "auto_renew": pd.Series(ar_grp, index=c.index),
        "entitlement_timing": pd.Series(r_grp, index=c.index),
        "structured_comparator": pd.Series(struct, index=c.index),
    }


def evaluate_subgroups(
    bundle: LandmarkBundle,
    *,
    min_n: int,
    min_events: int,
    min_nonevents: int,
) -> dict[str, Any]:
    labels = assign_subgroup_labels(bundle)
    out: dict[str, Any] = {}
    for dim, series in labels.items():
        groups = {}
        for level, _ in series.value_counts().items():
            mask = (series == level).to_numpy()
            groups[str(level)] = _subgroup_metrics(
                bundle,
                mask,
                min_n=min_n,
                min_events=min_events,
                min_nonevents=min_nonevents,
            )
        out[dim] = groups
    return out
