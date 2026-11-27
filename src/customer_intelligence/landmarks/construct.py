"""Construct point-in-time customer landmark analytical records (M1.C)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Sequence

from customer_intelligence.landmarks.features import (
    extract_landmark_features,
    observable_plan_from_prefix,
)
from customer_intelligence.landmarks.protocol import (
    FrozenProtocol,
    TemporalPartition,
    acquisition_month,
    assign_partition,
)
from customer_intelligence.lifecycle.reconstruct import (
    SameDayPolicy,
    SubscriptionEvent,
    reconstruct_customer,
    observable_state_at,
)


def _acq_episode(result):
    acq_id = result.customer.acquisition_episode_id
    if acq_id is None:
        return None
    for ep in result.episodes:
        if ep.episode_id == acq_id:
            return ep
    return None


def _monetary_targets(
    payments: Sequence[SubscriptionEvent],
    *,
    acquisition_date: date,
    landmark_date: date,
    h180_end: date,
    observation_end: date,
) -> dict[str, Any]:
    """Inclusive H180 monetary contract with observed / remaining split at landmark."""
    in_window = [
        e
        for e in payments
        if e.is_payment_eligible
        and acquisition_date <= e.transaction_date <= h180_end
    ]
    observed_events = [e for e in in_window if e.transaction_date <= landmark_date]
    remaining_events = [e for e in in_window if e.transaction_date > landmark_date]
    observed = int(sum(e.actual_amount_paid for e in observed_events))
    remaining = int(sum(e.actual_amount_paid for e in remaining_events))
    total = observed + remaining
    mature = h180_end <= observation_end
    return {
        "observed_payments_ntd": observed,
        "remaining_payments_ntd": remaining if mature else None,
        "total_h180_payments_ntd": total if mature else None,
        "monetary_label_mature": mature,
        "n_observed_payment_events_h180": len(observed_events),
        "n_remaining_payment_events_h180": len(remaining_events) if mature else None,
        "monetary_reconciliation_ok": (observed + remaining == total) if mature else None,
    }


def _survival_fields(
    *,
    full,
    cut,
    acquisition_date: date,
    landmark_date: date,
    landmark_state: str,
    proto: FrozenProtocol,
    landmark_within_observation: bool,
) -> dict[str, Any]:
    """Landmark-conditional first-effective-churn survival fields (acquisition-anchored)."""
    grace = proto.grace_days
    h150_end = proto.h150_end(acquisition_date)
    admin_ascertainment = proto.admin_ascertainment_cutoff()
    cut_ep = _acq_episode(cut)
    full_eff = full.customer.first_effective_churn_date
    full_conf = full.customer.first_confirmation_date

    expire = cut_ep.last_expire_date if cut_ep is not None else None
    expire_eq_landmark = bool(
        expire is not None and expire == landmark_date and landmark_state == "active"
    )
    expire_strictly_after = bool(expire is not None and expire > landmark_date)

    # Initial risk set: observable first-acquisition-episode active entitlement,
    # reliable anchor, expire strictly after landmark. Excludes grace, confirmed
    # post-acquisition churn, subsequent episodes, unresolved states.
    survival_risk_set_eligible = bool(
        landmark_within_observation
        and not cut.customer.acquisition_anchor_unresolved
        and landmark_state == "active"
        and cut_ep is not None
        and cut.customer.acquisition_episode_id == cut_ep.episode_id
        and expire_strictly_after
    )
    excluded_expire_on_landmark = bool(
        landmark_within_observation
        and not cut.customer.acquisition_anchor_unresolved
        and landmark_state == "active"
        and cut_ep is not None
        and expire_eq_landmark
    )

    # Outcome quality / censoring (does not feed risk-set eligibility).
    outcome_quality = "ok"
    censor_reason: str | None = None
    event_indicator: int | None = None
    duration_days: int | None = None
    effective_event_date: date | None = None
    confirmation_date: date | None = None

    if not survival_risk_set_eligible:
        return {
            "survival_risk_set_eligible": False,
            "excluded_expire_exactly_on_landmark": excluded_expire_on_landmark,
            "survival_origin_date": landmark_date,
            "observed_residual_duration_days": None,
            "effective_churn_event_indicator": None,
            "effective_event_date": None,
            "confirmation_date": None,
            "administrative_cutoff_date": proto.observation_end,
            "ascertainment_cutoff_date": admin_ascertainment,
            "evaluation_horizon_end_date": h150_end,
            "censoring_reason": None,
            "outcome_quality": "not_in_risk_set",
            "unconfirmed_effective_churn_flag": False,
            "unresolved_outcome_history_flag": False,
        }

    # Max residual under H150-from-acquisition.
    horizon_censor = h150_end
    # Conservative follow-up for claiming event-free / confirmed events.
    follow_up_cap = min(horizon_censor, admin_ascertainment)

    unresolved_outcome = bool(
        full.customer.acquisition_anchor_unresolved
        or full.customer.unresolved
        or (
            full.customer.first_episode_status
            in {"unresolved_invalid_expire", "unresolved_no_valid_entitlement"}
        )
    )
    # Incomplete grace on the acquisition episode at observation end without confirmation.
    acq_full = _acq_episode(full)
    incomplete_grace = bool(
        acq_full is not None and acq_full.status == "incomplete_grace_at_observation_end"
    )

    unconfirmed = False
    if full_eff is not None and landmark_date < full_eff <= h150_end:
        if full_conf is None or full_conf > admin_ascertainment:
            unconfirmed = True

    if unresolved_outcome or incomplete_grace:
        # Do not treat unresolved / incomplete grace as known event-free.
        outcome_quality = "unresolved_or_incomplete_grace"
        event_indicator = None
        duration_days = None
        censor_reason = "unresolved_outcome_history"
    elif (
        full_eff is not None
        and full_conf is not None
        and landmark_date < full_eff <= h150_end
        and full_conf <= admin_ascertainment
    ):
        event_indicator = 1
        effective_event_date = full_eff
        confirmation_date = full_conf
        duration_days = (full_eff - landmark_date).days
        outcome_quality = "confirmed_event"
        censor_reason = None
    elif unconfirmed:
        # Effective churn apparent but confirmation not available by ascertainment bound.
        outcome_quality = "unconfirmed_effective_churn"
        event_indicator = 0
        # Conservatively censor at day before effective event (still at risk until then)
        # without labeling the unconfirmed event.
        censor_at = min(follow_up_cap, full_eff - timedelta(days=1))
        if censor_at <= landmark_date:
            # No positive residual under conservative rule → exclude from labeled set.
            event_indicator = None
            duration_days = None
            censor_reason = "unconfirmed_event_no_positive_followup"
            outcome_quality = "excluded_unconfirmed_boundary"
        else:
            duration_days = (censor_at - landmark_date).days
            censor_reason = "unconfirmed_effective_churn"
    else:
        # No confirmed event in (landmark, H150]; censor at follow-up cap.
        # Require the event-free claim not to exceed what ascertainment supports.
        event_indicator = 0
        censor_at = follow_up_cap
        if censor_at <= landmark_date:
            event_indicator = None
            duration_days = None
            censor_reason = "no_positive_followup"
            outcome_quality = "excluded_no_followup"
        else:
            duration_days = (censor_at - landmark_date).days
            if horizon_censor <= admin_ascertainment:
                censor_reason = "administrative_horizon_h150"
            else:
                censor_reason = "ascertainment_cutoff"
            outcome_quality = "censored_event_free"

    if duration_days is not None and duration_days <= 0:
        event_indicator = None
        duration_days = None
        censor_reason = "non_positive_duration"
        outcome_quality = "excluded_non_positive_duration"

    return {
        "survival_risk_set_eligible": True,
        "excluded_expire_exactly_on_landmark": False,
        "survival_origin_date": landmark_date,
        "observed_residual_duration_days": duration_days,
        "effective_churn_event_indicator": event_indicator,
        "effective_event_date": effective_event_date,
        "confirmation_date": confirmation_date,
        "administrative_cutoff_date": proto.observation_end,
        "ascertainment_cutoff_date": admin_ascertainment,
        "evaluation_horizon_end_date": h150_end,
        "censoring_reason": censor_reason,
        "outcome_quality": outcome_quality,
        "unconfirmed_effective_churn_flag": unconfirmed,
        "unresolved_outcome_history_flag": unresolved_outcome or incomplete_grace,
    }


def build_customer_landmark_records(
    *,
    msno: str,
    acquisition_date: date,
    events: Sequence[SubscriptionEvent],
    registration_to_acquisition_days: int | None = None,
    proto: FrozenProtocol | None = None,
    grace_period_days: int = 30,
    same_day_policy: SameDayPolicy = SameDayPolicy.CANCEL_BEFORE_RENEW,
    landmarks_days: Sequence[int] = (30, 60),
) -> list[dict[str, Any]]:
    """Build one analytical record per (customer, landmark).

    Population C membership is retained regardless of lifecycle state.
    Features and risk-set eligibility use prefix replay (txn_date <= landmark).
    Monetary and survival outcomes use the approved contracts with explicit maturity.
    """
    protocol = proto or FrozenProtocol(
        name="h180_acquisition_cohort_calendar_v1",
        observation_end=date(2017, 3, 31),
        grace_days=grace_period_days,
        horizon_days=180,
        survival_horizon_days=150,
        landmarks=tuple(int(x) for x in landmarks_days),
        initial_train_acq_start=date(2015, 1, 1),
        initial_train_acq_end=date(2015, 4, 30),
        initial_fitting_date=date(2015, 11, 1),
        validation_acq_start=date(2015, 11, 1),
        validation_acq_end=date(2015, 12, 31),
        selection_and_final_refit_date=date(2016, 7, 1),
        held_out_acq_start=date(2016, 7, 1),
        held_out_acq_end=date(2016, 9, 30),
        march_coverage_sensitivity_heldout_acq_end=date(2016, 8, 31),
    )
    obs_end = protocol.observation_end
    partition = assign_partition(acquisition_date, protocol)
    acq_month = acquisition_month(acquisition_date)
    h180_end = protocol.h180_end(acquisition_date)

    full = reconstruct_customer(
        events,
        observation_end=obs_end,
        grace_period_days=grace_period_days,
        same_day_policy=same_day_policy,
        acquisition_date=acquisition_date,
        store_intervals=False,
    )

    rows: list[dict[str, Any]] = []
    for L in landmarks_days:
        landmark_date = acquisition_date + timedelta(days=int(L))
        landmark_within_observation = landmark_date <= obs_end

        cut = reconstruct_customer(
            events,
            observation_end=obs_end,
            grace_period_days=grace_period_days,
            same_day_policy=same_day_policy,
            acquisition_date=acquisition_date,
            as_of=landmark_date if landmark_within_observation else obs_end,
            store_intervals=False,
        )
        if landmark_within_observation:
            state = observable_state_at(
                cut,
                as_of=landmark_date,
                grace_period_days=grace_period_days,
                acquisition_date=acquisition_date,
            )
        else:
            state = "beyond_observation_end"

        # Features must not use information after the landmark.
        if landmark_within_observation:
            feature_prefix = [e for e in events if e.transaction_date <= landmark_date]
        else:
            feature_prefix = [e for e in events if e.transaction_date <= obs_end]

        features = extract_landmark_features(
            prefix_events=feature_prefix,
            cut=cut,
            acquisition_date=acquisition_date,
            landmark_date=landmark_date if landmark_within_observation else obs_end,
            landmark_state=state,
            registration_to_acquisition_days=registration_to_acquisition_days,
        )
        # Keep landmark_date as the true landmark even when beyond observation.
        features["landmark_lifecycle_state"] = state

        money = _monetary_targets(
            events,
            acquisition_date=acquisition_date,
            landmark_date=landmark_date,
            h180_end=h180_end,
            observation_end=obs_end,
        )

        survival = _survival_fields(
            full=full,
            cut=cut,
            acquisition_date=acquisition_date,
            landmark_date=landmark_date,
            landmark_state=state,
            proto=protocol,
            landmark_within_observation=landmark_within_observation,
        )

        cut_ep = _acq_episode(cut)
        plan = observable_plan_from_prefix(
            feature_prefix,
            acquisition_date=acquisition_date,
            acquisition_episode=cut_ep,
        )
        structured_comparator_eligible = bool(
            survival["survival_risk_set_eligible"]
            and plan.plan_days == 30
            and not plan.ambiguous
        )

        # Label availability at protocol cutoffs (monetary / survival separately).
        mon_at_fit = protocol.monetary_label_available_at(
            acquisition_date, protocol.initial_fitting_date
        )
        mon_at_sel = protocol.monetary_label_available_at(
            acquisition_date, protocol.selection_and_final_refit_date
        )
        # Survival label usable at a cutoff if either censored/event outcome is
        # ascertainable under that cutoff's confirmation bound.
        surv_ascertain_fit = protocol.initial_fitting_date - timedelta(days=grace_period_days)
        surv_ascertain_sel = (
            protocol.selection_and_final_refit_date - timedelta(days=grace_period_days)
        )

        def survival_label_ready(ascertain_cut: date) -> bool | None:
            if not survival["survival_risk_set_eligible"]:
                return None
            if survival["effective_churn_event_indicator"] is None:
                # Excluded / unresolved under admin protocol — not a usable label.
                return False
            if survival["effective_churn_event_indicator"] == 1:
                conf = survival["confirmation_date"]
                return conf is not None and conf <= ascertain_cut
            # Censored event-free: need follow-up through min(H150, ascertain_cut)
            need = min(protocol.h150_end(acquisition_date), ascertain_cut)
            return need > landmark_date

        row: dict[str, Any] = {
            "msno": msno,
            "landmark_days": int(L),
            "landmark_date": landmark_date,
            "acquisition_date": acquisition_date,
            "acquisition_month": acq_month,
            "temporal_partition": partition.value,
            "in_final_refit_population": partition
            in {
                TemporalPartition.INITIAL_TRAIN,
                TemporalPartition.VALIDATION,
            },
            "population_c_member": True,
            "landmark_within_observation": landmark_within_observation,
            "observable_landmark_eligible": landmark_within_observation
            and not cut.customer.acquisition_anchor_unresolved,
            "monetary_label_mature": money["monetary_label_mature"],
            "survival_risk_set_eligible": survival["survival_risk_set_eligible"],
            "structured_comparator_eligible": structured_comparator_eligible,
            "acquisition_episode_id": cut.customer.acquisition_episode_id,
            "acquisition_anchor_unresolved": cut.customer.acquisition_anchor_unresolved,
            "had_pre_acquisition_entitlement": cut.customer.had_pre_acquisition_entitlement,
            "same_day_policy": same_day_policy.value,
            # Label availability flags
            "monetary_label_available_at_initial_fit": mon_at_fit,
            "monetary_label_available_at_selection": mon_at_sel,
            "survival_label_available_at_initial_fit": survival_label_ready(
                surv_ascertain_fit
            ),
            "survival_label_available_at_selection": survival_label_ready(
                surv_ascertain_sel
            ),
            "held_out_march_coverage_sensitivity_member": (
                partition == TemporalPartition.HELD_OUT
                and acquisition_date
                <= protocol.march_coverage_sensitivity_heldout_acq_end
            ),
        }
        row.update(features)
        row.update(money)
        row.update(survival)
        # Observed payments must never overlap remaining window.
        if money["monetary_label_mature"]:
            row["target_observed_remaining_disjoint"] = True
        rows.append(row)

    return rows
