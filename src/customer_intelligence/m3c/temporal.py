"""Temporal error diagnostics over the residual-day grid."""

from __future__ import annotations

from typing import Any

import numpy as np

from customer_intelligence.m3b.evaluate import daily_brier_scores
from customer_intelligence.m3b.survival import event_probabilities
from customer_intelligence.m3c.data import LandmarkBundle, MODEL_KEYS


def daily_temporal_diagnostics(bundle: LandmarkBundle) -> dict[str, Any]:
    D = bundle.residual_max
    days = np.arange(0, D + 1, dtype=int)
    Y = bundle.Y
    obs_surv = Y.mean(axis=0)
    # Observed daily events: customers with event on residual day d
    # Under complete follow-up: event at duration d => Y(d-1)=1, Y(d)=0 for events
    # Simpler: indicator duration==d & event==1
    dur = bundle.customers["residual_duration_days"].to_numpy(dtype=int)
    ev = bundle.customers["event_indicator"].to_numpy(dtype=int)
    obs_events = np.zeros(D + 1, dtype=float)
    for d in days:
        obs_events[d] = float(np.sum((ev == 1) & (dur == d)))

    out: dict[str, Any] = {"residual_days": days.tolist(), "models": {}}
    brier_km = daily_brier_scores(bundle.survival["km"], Y)

    for key in MODEL_KEYS:
        S = bundle.survival[key]
        mean_pred = S.mean(axis=0)
        gap = mean_pred - obs_surv
        brier = daily_brier_scores(S, Y)
        if key == "km":
            # Reconstruct KM hazards from survival curve for expected event mass
            km_s = bundle.km_curve
            h = np.empty_like(km_s)
            h[0] = 1.0 - km_s[0]
            h[1:] = 1.0 - (km_s[1:] / np.clip(km_s[:-1], 1e-15, None))
            h = np.clip(h, 0.0, 1.0)
            H = np.tile(h.reshape(1, -1), (len(bundle.customers), 1))
            ev_prob = event_probabilities(H, S)
        else:
            ev_prob = event_probabilities(bundle.hazards[key], S)
        expected_events = ev_prob.sum(axis=0)
        out["models"][key] = {
            "mean_predicted_survival": mean_pred.tolist(),
            "observed_survival": obs_surv.tolist(),
            "signed_gap": gap.tolist(),
            "signed_gap_pp": (gap * 100.0).tolist(),
            "abs_gap_pp": (np.abs(gap) * 100.0).tolist(),
            "brier": brier.tolist(),
            "brier_minus_km": (brier - brier_km).tolist(),
            "expected_daily_event_count": expected_events.tolist(),
            "observed_daily_event_count": obs_events.tolist(),
        }

    # When negative aggregate gap first becomes material (|gap| > 1pp and negative)
    gap_full = np.asarray(out["models"]["full"]["signed_gap_pp"], dtype=float)
    first_neg = None
    first_material = None
    for d, g in enumerate(gap_full):
        if g < 0 and first_neg is None:
            first_neg = int(d)
        if g < -1.0 and first_material is None:
            first_material = int(d)
    out["full_gap_onset"] = {
        "first_negative_residual_day": first_neg,
        "first_material_neg1pp_residual_day": first_material,
        "terminal_gap_pp": float(gap_full[-1]),
    }
    return out


def entitlement_relative_event_mass(
    bundle: LandmarkBundle,
    *,
    window: int = 15,
) -> dict[str, Any]:
    """Compare predicted vs observed event mass by relative_day = residual_day - r."""
    r = bundle.customers["remaining_entitlement_days"].to_numpy(dtype=float)
    known = np.isfinite(r)
    dur = bundle.customers["residual_duration_days"].to_numpy(dtype=int)
    ev = bundle.customers["event_indicator"].to_numpy(dtype=int)
    D = bundle.residual_max
    rel_levels = list(range(-window, window + 1))
    out: dict[str, Any] = {"window": window, "relative_days": rel_levels, "models": {}}

    # Observed: among customers with known r, events at residual day d contribute to d-r
    obs = {rd: 0.0 for rd in rel_levels}
    denom_customers = int(np.sum(known))
    for i in np.where(known)[0]:
        if ev[i] != 1:
            continue
        rd = int(dur[i] - r[i])
        if -window <= rd <= window:
            obs[rd] += 1.0

    for key in ("temporal", "full"):
        H = bundle.hazards[key]
        S = bundle.survival[key]
        from customer_intelligence.m3b.survival import event_probabilities

        P = event_probabilities(H, S)
        exp = {rd: 0.0 for rd in rel_levels}
        for i in np.where(known)[0]:
            ri = float(r[i])
            for d in range(0, D + 1):
                rd = int(d - ri)
                if -window <= rd <= window:
                    exp[rd] += float(P[i, d])
        out["models"][key] = {
            "expected_event_mass": [exp[rd] for rd in rel_levels],
            "observed_event_mass": [obs[rd] for rd in rel_levels],
        }
    out["observed_event_mass"] = [obs[rd] for rd in rel_levels]
    out["n_customers_known_r"] = denom_customers
    out["denominator_note"] = (
        "Mass sums expected P(T=d) among validation customers with known r; "
        "not conditional on remaining at risk after post-landmark updates."
    )
    return out
