"""M4.A orchestration: descriptive monetary / renewal diagnostics only."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from customer_intelligence.m4a.amount_discrepancies import run_amount_discrepancies
from customer_intelligence.m4a.compare import summarize_train_val_differences
from customer_intelligence.m4a.config import M4AConfig
from customer_intelligence.m4a.constant_price import run_constant_price_diagnostics
from customer_intelligence.m4a.data import (
    assert_inputs,
    attach_payment_events,
    build_development_landmarks,
    build_remaining_payment_facts,
    connect,
    reconcile_populations,
)
from customer_intelligence.m4a.distributions import run_target_distributions
from customer_intelligence.m4a.expire_landmark import run_expire_equals_landmark
from customer_intelligence.m4a.features import run_feature_availability
from customer_intelligence.m4a.figures import write_figures
from customer_intelligence.m4a.frequency import run_frequency_diagnostics
from customer_intelligence.m4a.horizon import run_horizon_decomposition
from customer_intelligence.m4a.lifecycle_zero import run_lifecycle_zero_diagnostics
from customer_intelligence.m4a.schedule import run_schedule_diagnostics
from customer_intelligence.m4a.stability import run_amount_stability
from customer_intelligence.m4a.timing import run_timing_diagnostics
from customer_intelligence.m4a.variance_extension import run_variance_extension


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
        f.write("\n")


def run_m4a(cfg: M4AConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    assert_inputs(cfg)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.private_artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)

    print("m4a: load development landmarks (train/validation only)", flush=True)
    con = connect(cfg)
    build_development_landmarks(con, cfg)
    print("m4a: attach payment events", flush=True)
    attach_payment_events(con, cfg)
    print("m4a: remaining payment facts", flush=True)
    build_remaining_payment_facts(con, cfg)

    print("m4a: population reconciliation", flush=True)
    recon = reconcile_populations(con, cfg)
    _write_json(cfg.artifacts_dir / "population_reconciliation.json", recon)
    if not recon["all_expected_counts_match"]:
        raise RuntimeError(f"Population counts do not match expected: {recon['cells']}")
    if not recon["l30_l60_identical_within_partition"]:
        raise RuntimeError("L30/L60 customer identity mismatch within partition")
    if not recon["payment_reconstruction"]["label_reconciles"]:
        raise RuntimeError("Y_remaining does not match remaining_payments_ntd")
    if not recon["payment_reconstruction"]["horizon_reconciles"]:
        raise RuntimeError("Y_early + Y_tail identity failed")

    print("m4a: target distributions", flush=True)
    targets = run_target_distributions(con, cfg)
    _write_json(cfg.artifacts_dir / "target_distributions.json", targets)

    print("m4a: payment frequency", flush=True)
    frequency = run_frequency_diagnostics(con, cfg)
    _write_json(cfg.artifacts_dir / "payment_frequency.json", frequency)

    print("m4a: variance extension (N>0 and three-component)", flush=True)
    variance_ext = run_variance_extension(con, cfg)
    _write_json(cfg.artifacts_dir / "variance_extension.json", variance_ext)

    print("m4a: lifecycle / zero diagnostics", flush=True)
    lifecycle = run_lifecycle_zero_diagnostics(con, cfg)
    _write_json(cfg.artifacts_dir / "lifecycle_zero.json", lifecycle)

    print("m4a: H150/H180 decomposition", flush=True)
    horizon = run_horizon_decomposition(con, cfg)
    _write_json(cfg.artifacts_dir / "horizon_decomposition.json", horizon)

    print("m4a: hypothetical renewal schedule", flush=True)
    schedule = run_schedule_diagnostics(con, cfg)
    _write_json(cfg.artifacts_dir / "renewal_schedule.json", schedule)

    print("m4a: payment timing vs entitlement", flush=True)
    timing = run_timing_diagnostics(con, cfg)
    _write_json(cfg.artifacts_dir / "payment_timing.json", timing)

    print("m4a: amount / plan stability", flush=True)
    stability = run_amount_stability(con, cfg)
    _write_json(cfg.artifacts_dir / "amount_stability.json", stability)

    print("m4a: constant-price retrospective diagnostic", flush=True)
    constant_price = run_constant_price_diagnostics(con, cfg)
    _write_json(cfg.artifacts_dir / "constant_price.json", constant_price)

    print("m4a: amount discrepancy review", flush=True)
    discrepancies = run_amount_discrepancies(con, cfg)
    _write_json(cfg.artifacts_dir / "amount_discrepancies.json", discrepancies)

    print("m4a: expire-equals-landmark comparison", flush=True)
    expire_lm = run_expire_equals_landmark(con, cfg)
    _write_json(cfg.artifacts_dir / "expire_equals_landmark.json", expire_lm)

    print("m4a: feature availability", flush=True)
    features = run_feature_availability(con, cfg)
    _write_json(cfg.artifacts_dir / "feature_availability.json", features)

    print("m4a: train/validation contrasts", flush=True)
    contrasts = summarize_train_val_differences(
        target_cells=targets["cells"],
        frequency_cells=frequency["cells"],
        horizon_cells=horizon["cells"],
        lifecycle_cells=lifecycle["cells"],
        stability_plan_price=stability["partition_plan_price_change"],
        population_recon=recon,
    )
    _write_json(cfg.artifacts_dir / "train_validation_contrasts.json", contrasts)

    print("m4a: figures", flush=True)
    fig_names = write_figures(
        con,
        cfg.figures_dir,
        horizon=horizon,
        schedule=schedule,
        stability=stability,
    )

    review = {
        "scope": "Focused M4.A implementation review (not a repository audit)",
        "checks": [
            {
                "item": "development_partition_filtering",
                "status": "ok",
                "note": "dev_landmarks filters to initial_train/validation; held_out/outside_primary excluded with leak guards",
            },
            {
                "item": "distinct_eligible_payment_events",
                "status": "ok",
                "note": "Remaining facts join int_payment_events without collapsing same-day payloads",
            },
            {
                "item": "customer_landmark_join_cardinality",
                "status": "ok",
                "note": "Joins on (msno, landmark_days, temporal_partition); population recon enforces L30/L60 identity",
            },
            {
                "item": "same_day_payment_multiplicity",
                "status": "ok",
                "note": "remaining_same_day tracks max payments/day; events preserved in sums",
            },
            {
                "item": "population_vs_event_denominators",
                "status": "ok",
                "note": "Frequency/stability report customer-weighted and event-weighted blocks separately",
            },
            {
                "item": "null_safe_plan_price_change",
                "status": "ok_after_prior_fix",
                "note": (
                    "Earlier M4.A draft used IS DISTINCT FROM under LEFT JOIN and "
                    "inflated train change rates; corrected to M2 BOOL_OR with non-null "
                    "guards. No further change in this extension."
                ),
                "previous_incorrect_example": "train L30 structured plan-change ~0.62 under null-as-change",
                "corrected": "train L30 structured plan-change ~0.426 (M2-compatible)",
            },
            {
                "item": "variance_decomposition_weighting",
                "status": "ok",
                "note": "Population moments with weights n_k/n; three-component identity added and tested",
            },
            {
                "item": "expiration_equals_landmark",
                "status": "ok",
                "note": "Inclusive-active E0=T retained; grid excludes T from remaining opportunities; dedicated E0=T vs E0>T cell added",
            },
            {
                "item": "lag_end_date_previous_expire",
                "status": "ok_with_documented_limitation",
                "note": (
                    "LAG(end_date) by interval_id within episode is the entitlement "
                    "horizon after the prior update (including cancel adjustments). "
                    "Same-day multi-interval days are excluded as ambiguous. This is "
                    "the defensible attributable subset, not a claim of observed "
                    "intraday chronology."
                ),
            },
            {
                "item": "first_future_mae_denominator",
                "status": "clarified_not_a_bug",
                "note": (
                    "Overall MAE includes exact matches (abs error 0). High exact-match "
                    "rates imply large conditional MAE among non-matches; now reported "
                    "explicitly in amount_discrepancies.json."
                ),
            },
        ],
        "corrections_in_this_extension": [
            "No changes to previously published M4.A population or horizon identities.",
            "Plan/price NULL-safe fix was already applied before this extension.",
            "Added conditional/three-component variance, constant-price, discrepancy, and E0=T modules.",
        ],
    }
    _write_json(cfg.artifacts_dir / "implementation_review.json", review)

    # Final held-out / outside_primary guard
    leak = con.execute(
        """
        SELECT COUNT(*) FROM analysis.dev_landmarks
        WHERE temporal_partition IN ('held_out', 'outside_primary')
        """
    ).fetchone()[0]
    if leak:
        raise RuntimeError("Excluded partitions present in development landmarks")

    elapsed = time.perf_counter() - t0
    summary = {
        "milestone": "M4.A",
        "status": "complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(elapsed, 1),
        "population_reconciliation": recon,
        "held_out_excluded": True,
        "outside_primary_excluded": True,
        "predictive_models_fitted": False,
        "survival_models_refit": False,
        "artifacts": {
            "population_reconciliation": "artifacts/m4a/population_reconciliation.json",
            "target_distributions": "artifacts/m4a/target_distributions.json",
            "payment_frequency": "artifacts/m4a/payment_frequency.json",
            "variance_extension": "artifacts/m4a/variance_extension.json",
            "lifecycle_zero": "artifacts/m4a/lifecycle_zero.json",
            "horizon_decomposition": "artifacts/m4a/horizon_decomposition.json",
            "renewal_schedule": "artifacts/m4a/renewal_schedule.json",
            "payment_timing": "artifacts/m4a/payment_timing.json",
            "amount_stability": "artifacts/m4a/amount_stability.json",
            "constant_price": "artifacts/m4a/constant_price.json",
            "amount_discrepancies": "artifacts/m4a/amount_discrepancies.json",
            "expire_equals_landmark": "artifacts/m4a/expire_equals_landmark.json",
            "feature_availability": "artifacts/m4a/feature_availability.json",
            "train_validation_contrasts": "artifacts/m4a/train_validation_contrasts.json",
            "implementation_review": "artifacts/m4a/implementation_review.json",
            "figures": fig_names,
        },
        "extension": "conditional_variance_constant_price_e0_review",
        "constraints_honored": [
            "Development partitions only (initial_train, validation)",
            "Held-out and outside_primary excluded early",
            "No monetary prediction model fitting",
            "No survival refit / new survival predictions",
            "Upstream M1/M2/M3 definitions unchanged",
            "Public documentation unmodified",
        ],
        "boundary_conventions": {
            "remaining_window": "(landmark_date, acquisition_date + 180]",
            "y_early": "(landmark_date, acquisition_date + 150]",
            "y_tail": "(acquisition_date + 150, acquisition_date + 180]",
            "landmark_day_payments": "observed / excluded from remaining",
            "same_day_eligible_payments": "preserved as distinct events",
        },
    }
    _write_json(cfg.artifacts_dir / "m4a_run_summary.json", summary)
    _write_json(
        cfg.private_artifacts_dir / "run_m4a_console.json",
        {
            "runtime_seconds": summary["runtime_seconds"],
            "all_expected_counts_match": recon["all_expected_counts_match"],
            "figures": fig_names,
        },
    )
    con.close()
    return summary
