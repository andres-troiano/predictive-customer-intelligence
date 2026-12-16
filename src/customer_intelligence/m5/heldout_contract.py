"""Outcome-blind held-out column allowlist and forbidden-column enforcement."""

from __future__ import annotations

# Columns permitted at the DuckDB projection boundary for M5.B inference.
# Administrative maturity and PIT eligibility are allowed; post-landmark outcomes are not.

ALLOWED_KEY_COLS = [
    "msno",
    "landmark_days",
    "landmark_date",
    "acquisition_date",
    "acquisition_month",
    "temporal_partition",
]

ALLOWED_ADMIN_ELIGIBILITY_COLS = [
    "landmark_within_observation",
    "observable_landmark_eligible",
    "population_c_member",
    "in_final_refit_population",
    "held_out_march_coverage_sensitivity_member",
    # Administrative maturity: A+180 <= observation_end (not an outcome value)
    "monetary_label_mature",
    "monetary_label_available_at_initial_fit",
    "monetary_label_available_at_selection",
    # PIT eligibility (prefix reconstruct at landmark)
    "survival_risk_set_eligible",
    "structured_comparator_eligible",
    "acquisition_episode_id",
    "acquisition_anchor_unresolved",
    "had_pre_acquisition_entitlement",
    "same_day_policy",
]

ALLOWED_FEATURE_COLS = [
    "registration_to_acquisition_days",
    "cum_observed_payment_amount_ntd",
    "n_observed_payments",
    "n_observed_transactions",
    "last_eligible_payment_amount_ntd",
    "mean_eligible_payment_amount_ntd",
    "days_since_last_payment",
    "days_since_last_transaction",
    "observable_plan_days",
    "observable_plan_list_price",
    "observable_is_auto_renew",
    "observable_plan_ambiguous",
    "n_cancel_events_observed",
    "n_renewal_like_events_observed",
    "had_observable_plan_change",
    "landmark_lifecycle_state",
    "remaining_entitlement_days",
    "n_historical_episodes_before_acquisition",
    "prefix_n_same_day_multi_event_days",
    "prefix_n_ignored_invalid_events",
    "prefix_acquisition_anchor_unresolved",
]

# PIT survival surface flags (not realized survival outcomes)
ALLOWED_PIT_SURVIVAL_SURFACE = [
    "expire_equals_landmark",
    "excluded_expire_exactly_on_landmark",
    "survival_origin_date",
]

# Known-through-landmark monetary partials (required for total-value reconstruction)
ALLOWED_OBSERVED_MONETARY = [
    "observed_payments_ntd",
    "n_observed_payment_events_h180",
]

ALLOWED_COLUMNS = (
    ALLOWED_KEY_COLS
    + ALLOWED_ADMIN_ELIGIBILITY_COLS
    + ALLOWED_FEATURE_COLS
    + ALLOWED_PIT_SURVIVAL_SURFACE
    + ALLOWED_OBSERVED_MONETARY
)

FORBIDDEN_OUTCOME_COLUMNS = [
    # Monetary outcomes / post-landmark
    "remaining_payments_ntd",
    "total_h180_payments_ntd",
    "n_remaining_payment_events_h180",
    "monetary_reconciliation_ok",
    "target_observed_remaining_disjoint",
    # Survival outcomes
    "observed_residual_duration_days",
    "effective_churn_event_indicator",
    "effective_event_date",
    "confirmation_date",
    "observation_cutoff_date",
    "effective_event_cutoff_date",
    "administrative_cutoff_date",
    "ascertainment_cutoff_date",
    "evaluation_horizon_end_date",
    "censoring_reason",
    "outcome_quality",
    "unconfirmed_effective_churn_flag",
    "unresolved_outcome_history_flag",
    "incomplete_grace_at_observation_end",
    "zero_calendar_duration_event",
    "survival_label_available_at_initial_fit",
    "survival_label_available_at_selection",
]


def assert_no_forbidden_columns(columns: list[str] | set[str], *, context: str) -> None:
    present = sorted(set(columns) & set(FORBIDDEN_OUTCOME_COLUMNS))
    if present:
        raise RuntimeError(f"Forbidden outcome columns present in {context}: {present}")


def assert_only_allowed_columns(columns: list[str] | set[str], *, context: str) -> None:
    extra = sorted(set(columns) - set(ALLOWED_COLUMNS))
    if extra:
        raise RuntimeError(f"Unexpected columns in {context}: {extra}")
    assert_no_forbidden_columns(columns, context=context)
