"""Structural entitlement diagnostic (train-only) for M3.B."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def entitlement_churn_diagnostic(train: pd.DataFrame, landmark_days: int) -> dict[str, Any]:
    """Summarize relationship between residual event day d and entitlement r at T.

    Uses initial_train only. Verifies expire-on-landmark maps to r=0 via counts
    of day-0 events among r=0 vs r>0.
    """
    t = train.loc[
        (train["landmark_days"] == landmark_days) & train["outcome_usable"]
    ].copy()
    r = t["remaining_entitlement_days"]
    known = r.notna()
    unknown = ~known
    ev = t.loc[t["event_indicator"] == 1]
    d = ev["residual_duration_days"].to_numpy(dtype=float)
    rr = ev["remaining_entitlement_days"].to_numpy(dtype=float)

    r0 = t.loc[known & (r == 0)]
    rp = t.loc[known & (r > 0)]
    day0_r0 = int(
        ((r0["event_indicator"] == 1) & (r0["residual_duration_days"] == 0)).sum()
    )
    day0_rp = int(
        ((rp["event_indicator"] == 1) & (rp["residual_duration_days"] == 0)).sum()
    )

    n_lt = int(np.sum(d < rr)) if len(ev) else 0
    n_eq = int(np.sum(d == rr)) if len(ev) else 0
    n_gt = int(np.sum(d > rr)) if len(ev) else 0

    return {
        "landmark_days": landmark_days,
        "n_customers": int(len(t)),
        "n_r_known": int(known.sum()),
        "n_r_unknown": int(unknown.sum()),
        "n_events": int(len(ev)),
        "n_events_d_lt_r": n_lt,
        "n_events_d_eq_r": n_eq,
        "n_events_d_gt_r": n_gt,
        "n_r_equals_0": int(len(r0)),
        "n_r_gt_0": int(len(rp)),
        "day0_event_count_r0": day0_r0,
        "day0_event_rate_r0": (day0_r0 / len(r0)) if len(r0) else None,
        "day0_event_count_r_gt_0": day0_rp,
        "day0_event_rate_r_gt_0": (day0_rp / len(rp)) if len(rp) else None,
        "r_convention_note": (
            "remaining_entitlement_days = last_expire - landmark; expire on T => r=0"
        ),
    }


def structural_decision_report(
    diagnostics_by_landmark: dict[str, Any],
) -> dict[str, Any]:
    """Apply decision rule A vs B from domain contract + train diagnostics.

    Lifecycle contract: post-landmark cancellations may shorten expiration, so
    effective churn before the landmark-observed expire (d < r) is possible.
    Training shows nonzero d < r counts. Therefore decision B: no hard zero-hazard.
    """
    any_lt = any(
        int(v.get("n_events_d_lt_r", 0)) > 0 for v in diagnostics_by_landmark.values()
    )
    return {
        "decision": "B",
        "apply_deterministic_zero_hazard": False,
        "domain_contract": (
            "Effective churn equals the acquisition episode's final last_expire. "
            "Cancellations after the landmark can set membership_expire_date earlier "
            "than the expire observed at T, so d < r is contractually possible. "
            "Non-cancel updates do not shorten entitlement, but cancels do. "
            "Structural impossibility of d < r is therefore not established."
        ),
        "training_evidence": {
            "any_landmark_with_d_lt_r_events": any_lt,
            "by_landmark": {
                k: {
                    "n_events_d_lt_r": v["n_events_d_lt_r"],
                    "n_events_d_eq_r": v["n_events_d_eq_r"],
                    "n_events_d_gt_r": v["n_events_d_gt_r"],
                }
                for k, v in diagnostics_by_landmark.items()
            },
        },
        "rule_application": (
            "Decision B: retain d < r intervals in the likelihood; use d-vs-r "
            "indicators as ordinary predictors; do not impose hard zero hazards."
        ),
    }


def count_validation_d_lt_r(val: pd.DataFrame, landmark_days: int) -> dict[str, Any]:
    """Report validation events with d < r (validity check; not used for fitting)."""
    v = val.loc[
        (val["landmark_days"] == landmark_days)
        & val["outcome_usable"]
        & (val["event_indicator"] == 1)
        & val["remaining_entitlement_days"].notna()
    ]
    d = v["residual_duration_days"].to_numpy(dtype=float)
    r = v["remaining_entitlement_days"].to_numpy(dtype=float)
    n_lt = int(np.sum(d < r))
    return {
        "landmark_days": landmark_days,
        "n_events": int(len(v)),
        "n_events_d_lt_r": n_lt,
        "note": "Reported for transparency under decision B; not a model restriction.",
    }
