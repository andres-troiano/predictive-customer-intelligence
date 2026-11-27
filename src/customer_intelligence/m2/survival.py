"""Nonparametric first-effective-churn survival for M2."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from customer_intelligence.landmarks.protocol import frozen_protocol
from customer_intelligence.m2.config import M2Config
from customer_intelligence.m2.km import empirical_hazard_table, kaplan_meier


def _parts_sql(partitions: tuple[str, ...]) -> str:
    return ", ".join(f"'{p}'" for p in partitions)


def _acquisition_anchored_frame(
    con: duckdb.DuckDBPyConnection, cfg: M2Config
) -> pd.DataFrame:
    """Build acquisition-anchored survival rows for development customers.

    Uses M1.B lifecycle effective/confirmation dates with single-grace
    ascertainment under the administrative observation cutoff.
    """
    life = str(cfg.m1b_lifecycle_parquet)
    proto = frozen_protocol(
        observation_end=cfg.observation_end,
        grace_days=cfg.grace_period_days,
        horizon_days=cfg.horizon_days,
        survival_horizon_days=cfg.survival_horizon_days,
    )
    obs_cut = proto.observation_cutoff()
    eff_cut = proto.effective_event_cutoff()
    h = cfg.survival_horizon_days

    df = con.execute(
        f"""
        SELECT
          c.msno,
          c.acquisition_date,
          c.acquisition_month,
          c.temporal_partition,
          l.first_effective_churn_date,
          l.first_confirmation_date,
          l.acquisition_anchor_unresolved,
          l.first_episode_status,
          l.unresolved
        FROM analysis.dev_customers c
        LEFT JOIN read_parquet('{life}') l USING (msno)
        """
    ).df()

    durations: list[float] = []
    events: list[int] = []
    qualities: list[str] = []
    keep_mask: list[bool] = []

    for row in df.itertuples(index=False):
        acq: date = row.acquisition_date
        if isinstance(acq, pd.Timestamp):
            acq = acq.date()
        h150_end = acq + timedelta(days=h)
        follow_cap = min(h150_end, eff_cut)

        if bool(row.acquisition_anchor_unresolved) or (
            bool(row.unresolved)
            and row.first_episode_status
            in {"unresolved_invalid_expire", "unresolved_no_valid_entitlement"}
        ):
            keep_mask.append(False)
            durations.append(np.nan)
            events.append(0)
            qualities.append("unresolved_excluded")
            continue

        eff = row.first_effective_churn_date
        conf = row.first_confirmation_date
        if isinstance(eff, pd.Timestamp):
            eff = eff.date()
        if isinstance(conf, pd.Timestamp):
            conf = conf.date()

        # Incomplete grace at obs end: treat as unconfirmed if expire known via status
        incomplete = row.first_episode_status == "incomplete_grace_at_observation_end"

        if (
            eff is not None
            and not pd.isna(eff)
            and acq <= eff <= h150_end
            and conf is not None
            and not pd.isna(conf)
            and conf <= obs_cut
        ):
            durations.append(float((eff - acq).days))
            events.append(1)
            qualities.append("confirmed_event")
            keep_mask.append(True)
        elif (
            eff is not None
            and not pd.isna(eff)
            and acq <= eff <= h150_end
            and (conf is None or pd.isna(conf) or conf > obs_cut or incomplete)
        ):
            # Unconfirmed residual event: censor at effective date (conservative)
            # and exclude from event-free claims beyond confirmation capacity.
            # Protocol: incomplete grace is not event-free through grace end.
            # For KM descriptive analysis, censor at min(eff, follow_cap) without event.
            censor_date = min(eff, follow_cap)
            durations.append(float((censor_date - acq).days))
            events.append(0)
            qualities.append("unconfirmed_censored")
            keep_mask.append(True)
        else:
            # Event-free through follow_cap
            durations.append(float((follow_cap - acq).days))
            events.append(0)
            qualities.append("censored_event_free")
            keep_mask.append(True)

    out = df.copy()
    out["duration_days"] = durations
    out["event"] = events
    out["outcome_quality"] = qualities
    out["include_in_km"] = keep_mask
    return out


def _landmark_survival_frame(
    con: duckdb.DuckDBPyConnection, cfg: M2Config, landmark_days: int
) -> pd.DataFrame:
    parts = _parts_sql(cfg.development_partitions)
    glob = cfg.m1c_landmarks_glob
    return con.execute(
        f"""
        SELECT
          msno,
          temporal_partition,
          acquisition_date,
          acquisition_month,
          landmark_days,
          landmark_date,
          observed_residual_duration_days AS duration_days,
          CAST(effective_churn_event_indicator AS INTEGER) AS event,
          outcome_quality,
          zero_calendar_duration_event,
          expire_equals_landmark,
          evaluation_horizon_end_date,
          observation_cutoff_date,
          effective_event_cutoff_date
        FROM read_parquet('{glob}')
        WHERE temporal_partition IN ({parts})
          AND landmark_days = {int(landmark_days)}
          AND survival_risk_set_eligible
          AND observed_residual_duration_days IS NOT NULL
          AND effective_churn_event_indicator IS NOT NULL
          AND outcome_quality IN ('confirmed_event', 'censored_event_free')
        """
    ).df()


def _sample_curve_arrays(curve, max_points: int = 200) -> dict[str, Any]:
    n = int(curve.times.size)
    if n == 0:
        return curve.to_dict()
    if n <= max_points:
        payload = curve.to_dict()
        payload["sampled"] = False
        return payload
    idx = np.unique(
        np.concatenate(
            [
                np.arange(min(20, n)),
                np.linspace(0, n - 1, max_points - 40).astype(int),
                np.arange(max(0, n - 20), n),
            ]
        )
    )
    return {
        "times": [float(x) for x in curve.times[idx]],
        "survival": [float(x) for x in curve.survival[idx]],
        "survival_ci_low": [float(x) for x in curve.survival_ci_low[idx]],
        "survival_ci_high": [float(x) for x in curve.survival_ci_high[idx]],
        "n_risk": [int(x) for x in curve.n_risk[idx]],
        "n_event": [int(x) for x in curve.n_event[idx]],
        "n_total": curve.n_total,
        "n_events_total": curve.n_events_total,
        "confidence_level": curve.confidence_level,
        "time_encoding": curve.time_encoding,
        "notes": curve.notes,
        "sampled": True,
        "full_n_event_times": n,
    }


def _curve_summary(curve, *, label: str, horizon: float | None = None) -> dict[str, Any]:
    payload = {
        "label": label,
        "n_total": curve.n_total,
        "n_events_total": curve.n_events_total,
        "time_encoding": curve.time_encoding,
        "notes": curve.notes,
        "confidence_level": curve.confidence_level,
        "n_event_times": int(curve.times.size),
        "survival_at_selected": {},
        "curve": _sample_curve_arrays(curve),
    }
    if horizon is not None:
        payload["survival_at_selected"][f"t={horizon}"] = curve.survival_at(horizon)
    return payload


def run_survival_analysis(
    con: duckdb.DuckDBPyConnection, cfg: M2Config
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (aggregate diagnostics, private curve objects for figures)."""
    conf = cfg.km_confidence_level
    encoding = cfg.time_encoding

    # --- Acquisition-anchored ---
    acq_df = _acquisition_anchored_frame(con, cfg)
    acq_km_df = acq_df.loc[acq_df["include_in_km"]].copy()
    quality_counts = (
        acq_df["outcome_quality"].value_counts(dropna=False).to_dict()
    )
    by_part_acq: dict[str, Any] = {}
    curves: dict[str, Any] = {}

    for part, sub in acq_km_df.groupby("temporal_partition"):
        curve = kaplan_meier(
            sub["duration_days"].to_numpy(dtype=float),
            sub["event"].to_numpy(dtype=int),
            confidence_level=conf,
            time_encoding=encoding["acquisition_km"],
            notes=(
                "Acquisition-anchored first-effective-churn KM. "
                "Not the probability of currently active entitlement. "
                f"H150 horizon; single-grace ascertainment; C={cfg.observation_end}."
            ),
        )
        by_part_acq[str(part)] = _curve_summary(
            curve, label=f"acquisition_{part}", horizon=float(cfg.survival_horizon_days)
        )
        curves[f"acquisition_{part}"] = curve

    # Pooled development
    curve_all = kaplan_meier(
        acq_km_df["duration_days"].to_numpy(dtype=float),
        acq_km_df["event"].to_numpy(dtype=int),
        confidence_level=conf,
        time_encoding=encoding["acquisition_km"],
        notes="Pooled development (train∪validation) acquisition-anchored KM.",
    )
    by_part_acq["development_pooled"] = _curve_summary(
        curve_all,
        label="acquisition_development_pooled",
        horizon=float(cfg.survival_horizon_days),
    )
    curves["acquisition_development_pooled"] = curve_all

    hazard_acq = empirical_hazard_table(
        acq_km_df["duration_days"].to_numpy(dtype=float),
        acq_km_df["event"].to_numpy(dtype=int),
        bin_edges=np.array([0, 15, 30, 45, 60, 90, 120, 150], dtype=float),
    )

    # --- Landmark-conditional ---
    landmark_out: dict[str, Any] = {}
    for L in cfg.landmarks_days:
        lm = _landmark_survival_frame(con, cfg, L)
        residual_horizon = cfg.survival_horizon_days - L
        zero_n = int(lm["zero_calendar_duration_event"].fillna(False).sum())
        part_summaries: dict[str, Any] = {}
        for part, sub in lm.groupby("temporal_partition"):
            curve = kaplan_meier(
                sub["duration_days"].to_numpy(dtype=float),
                sub["event"].to_numpy(dtype=int),
                confidence_level=conf,
                time_encoding=encoding["landmark_km"],
                notes=(
                    f"Landmark-conditional KM at L{L} on inclusive-active risk set. "
                    f"Calendar residual duration retained (including 0). "
                    f"Residual H150 horizon = {residual_horizon} days. "
                    f"{encoding['zero_duration_policy']}"
                ),
            )
            part_summaries[str(part)] = _curve_summary(
                curve, label=f"L{L}_{part}", horizon=float(residual_horizon)
            )
            curves[f"L{L}_{part}"] = curve

        curve_pool = kaplan_meier(
            lm["duration_days"].to_numpy(dtype=float),
            lm["event"].to_numpy(dtype=int),
            confidence_level=conf,
            time_encoding=encoding["landmark_km"],
            notes=f"Pooled development landmark-conditional KM at L{L}.",
        )
        part_summaries["development_pooled"] = _curve_summary(
            curve_pool, label=f"L{L}_development_pooled", horizon=float(residual_horizon)
        )
        curves[f"L{L}_development_pooled"] = curve_pool

        # Risk/event counts by outcome quality already filtered; report events/zeros
        hazard = empirical_hazard_table(
            lm["duration_days"].to_numpy(dtype=float),
            lm["event"].to_numpy(dtype=int),
            bin_edges=np.array(
                [0, 1, 15, 30, 45, 60, 90, residual_horizon + 1], dtype=float
            ),
        )
        landmark_out[str(L)] = {
            "n_risk_set_analyzed": int(len(lm)),
            "n_events": int(lm["event"].sum()),
            "n_censored": int((lm["event"] == 0).sum()),
            "n_zero_calendar_duration_events": zero_n,
            "residual_horizon_days": residual_horizon,
            "by_partition": part_summaries,
            "empirical_hazard": hazard,
            "outcome_quality_counts": lm["outcome_quality"]
            .value_counts(dropna=False)
            .astype(int)
            .to_dict(),
        }

    # Model-selection evidence (descriptive)
    event_times = acq_km_df.loc[acq_km_df["event"] == 1, "duration_days"]
    timing_evidence = {
        "acquisition_event_time_quartiles_days": {
            "q25": float(event_times.quantile(0.25)) if len(event_times) else None,
            "q50": float(event_times.quantile(0.50)) if len(event_times) else None,
            "q75": float(event_times.quantile(0.75)) if len(event_times) else None,
        },
        "share_events_on_day_0_to_30": (
            float((event_times <= 30).mean()) if len(event_times) else None
        ),
        "share_events_on_day_31_to_60": (
            float(((event_times > 30) & (event_times <= 60)).mean())
            if len(event_times)
            else None
        ),
        "share_events_exactly_multiple_of_30": (
            float((event_times % 30 == 0).mean()) if len(event_times) else None
        ),
        "interpretation_for_m3": (
            "Billing-aligned event mass near 30-day multiples and landmark-zero "
            "calendar durations favor careful discrete-time or inclusive-day encoding; "
            "smooth residual hazards after the first cycle may still admit a Cox model "
            "on an appropriate time scale. M2 does not fit either model."
        ),
    }

    diagnostics = {
        "concepts": {
            "first_churn_survival": (
                "KM estimates time-to-first-effective-churn survival under right censoring."
            ),
            "active_entitlement": (
                "Contemporaneous service entitlement; not equal to KM survival."
            ),
            "confirmed_churn_status": (
                "Ascertained after grace; distinct from effective-event timing."
            ),
        },
        "ascertainment": {
            "observation_cutoff_C": cfg.observation_end.isoformat(),
            "effective_event_cutoff": (
                cfg.observation_end - timedelta(days=cfg.grace_period_days)
            ).isoformat(),
            "rule": "confirmation_date <= C; equivalently E <= C-30 (grace once)",
        },
        "time_encoding": encoding,
        "acquisition_anchored": {
            "n_development_customers": int(len(acq_df)),
            "n_included_in_km": int(acq_km_df.shape[0]),
            "outcome_quality_counts": {str(k): int(v) for k, v in quality_counts.items()},
            "by_partition_and_pooled": by_part_acq,
            "empirical_hazard": hazard_acq,
            "primary_horizon_h150": cfg.survival_horizon_days,
        },
        "landmark_conditional": landmark_out,
        "timing_evidence_for_model_selection": timing_evidence,
    }
    return diagnostics, curves
