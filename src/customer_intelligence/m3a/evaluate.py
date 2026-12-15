"""Validation evaluation of frozen train-only KM predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from customer_intelligence.m3a.km_daily import DailyKM, fit_daily_km


def _survived_beyond(duration: int, event: int, d: int) -> bool | None:
    """Indicator 1{T > d} when status is known at d; None if unknown."""
    if event == 1:
        return bool(duration > d)
    # Censored at `duration`: known event-free through duration inclusive.
    if duration >= d:
        return True
    return None


def evaluate_km_on_validation(
    km: DailyKM,
    val: pd.DataFrame,
    *,
    eval_days: list[int],
) -> dict[str, Any]:
    """Score predicted S(d) vs observed survival beyond d on usable validation rows."""
    usable = val.loc[val["outcome_usable"]].copy()
    n = int(len(usable))
    early = int((usable["outcome_class"] == "censored_early").sum())
    unconfirmed = int((usable["outcome_class"] == "unconfirmed_censored").sum())
    complete = bool(
        usable["followup_complete_h150"].all()
        and early == 0
        and unconfirmed == 0
    ) if n else False

    # Observed KM on validation (evaluation reference only)
    obs_km = fit_daily_km(
        usable["residual_duration_days"].to_numpy(dtype=int),
        usable["event_indicator"].to_numpy(dtype=int),
        residual_max_day=km.residual_max_day,
        landmark_days=km.landmark_days,
        fit_partition="validation_reference",
        observation_cutoff="",
    )

    metrics: list[dict[str, Any]] = []
    for d in eval_days:
        pred = km.survival_at(d)
        obs = obs_km.survival_at(d)
        # Individual Brier among cases with known status at d
        known_mask = []
        y = []
        for row in usable.itertuples(index=False):
            ind = _survived_beyond(
                int(row.residual_duration_days), int(row.event_indicator), int(d)
            )
            if ind is None:
                known_mask.append(False)
            else:
                known_mask.append(True)
                y.append(1.0 if ind else 0.0)
        known_mask_a = np.asarray(known_mask, dtype=bool)
        n_known = int(known_mask_a.sum())
        n_unknown = int((~known_mask_a).sum())
        brier = None
        brier_flag = None
        if pred is None:
            brier_flag = "unsupported_prediction_day"
        elif n_unknown > 0 and not complete:
            brier_flag = "early_censoring_unknown_status"
            if n_known > 0:
                yy = np.asarray(y, dtype=float)
                brier = float(np.mean((pred - yy) ** 2))
                brier_flag = "partial_known_only_review"
        elif n_known == n and pred is not None:
            yy = np.asarray(y, dtype=float)
            brier = float(np.mean((pred - yy) ** 2))
        gap_pp = None
        if pred is not None and obs is not None:
            gap_pp = float((pred - obs) * 100.0)
        metrics.append(
            {
                "residual_day": int(d),
                "acquisition_age": int(km.landmark_days + d),
                "n_validation_usable": n,
                "n_known_status": n_known,
                "n_unknown_status": n_unknown,
                "predicted_survival": pred,
                "observed_survival": obs,
                "signed_gap_pp": gap_pp,
                "brier": brier,
                "brier_flag": brier_flag,
            }
        )

    return {
        "landmark_days": km.landmark_days,
        "n_validation_eligible": int(len(val)),
        "n_validation_usable": n,
        "complete_followup": complete,
        "n_early_censor": early,
        "n_unconfirmed_censor": unconfirmed,
        "metrics": metrics,
        "observed_curve_terminal": obs_km.survival_at(km.residual_max_day),
        "predicted_curve_terminal": km.survival_at(km.residual_max_day),
    }


def plot_km_validation(
    km: DailyKM,
    val: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot train KM prediction vs observed validation survival."""
    usable = val.loc[val["outcome_usable"]]
    obs = fit_daily_km(
        usable["residual_duration_days"].to_numpy(dtype=int),
        usable["event_indicator"].to_numpy(dtype=int),
        residual_max_day=km.residual_max_day,
        landmark_days=km.landmark_days,
        fit_partition="validation_reference",
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    # Step from S(-1)=1
    t_pred = np.concatenate(([-1], km.days))
    s_pred = np.concatenate(([1.0], km.survival))
    t_obs = np.concatenate(([-1], obs.days))
    s_obs = np.concatenate(([1.0], obs.survival))
    ax.step(t_pred, s_pred, where="post", label="Train KM prediction", color="#1f4e79")
    ax.step(t_obs, s_obs, where="post", label="Validation observed", color="#b85c38")
    ax.set_xlabel("Residual day after landmark")
    ax.set_ylabel("S(d) = P(T > d)")
    ax.set_title(f"L{km.landmark_days}: train KM vs validation survival")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
