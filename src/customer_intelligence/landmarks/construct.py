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
    frozen_protocol,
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
    observation_cutoff: date | None = None,
) -> dict[str, Any]:
    """Landmark-conditional first-effective-churn survival fields (acquisition-anchored).

    Ascertainment (grace applied once):
      observation_cutoff C — last date outcomes may be observed
      effective_event_cutoff = C - grace — latest effective date confirmable by C
      confirmed event ascertainable iff confirmation_date <= C
        (equivalently effective_event_date <= C - grace)

    Risk set: inclusive-active (expire >= landmark) first-acquisition-episode active.
    Calendar residual duration may be zero when effective churn falls on the landmark.
    """
    obs_cut = proto.observation_cutoff(observation_cutoff)
    eff_cut = proto.effective_event_cutoff(obs_cut)
    h150_end = proto.h150_end(acquisition_date)
    cut_ep = _acq_episode(cut)
    acq_full = _acq_episode(full)
    full_eff = full.customer.first_effective_churn_date
    full_conf = full.customer.first_confirmation_date
    # Incomplete grace: effective churn is the last expire, but confirmation is
    # not yet observed by C. Use prospective dates for residual/unconfirmed logic.
    if (
        full_eff is None
        and acq_full is not None
        and acq_full.status == "incomplete_grace_at_observation_end"
    ):
        full_eff = acq_full.last_expire_date
        if full_conf is None:
            full_conf = acq_full.confirmation_date

    expire = cut_ep.last_expire_date if cut_ep is not None else None
    expire_equals_landmark = bool(
        expire is not None and expire == landmark_date and landmark_state == "active"
    )
    expire_on_or_after_landmark = bool(
        expire is not None and expire >= landmark_date
    )

    # Inclusive-active risk set: active first-acquisition-episode entitlement with
    # expire >= landmark. Excludes grace, confirmed churned, reactivated, unresolved.
    survival_risk_set_eligible = bool(
        landmark_within_observation
        and not cut.customer.acquisition_anchor_unresolved
        and landmark_state == "active"
        and cut_ep is not None
        and cut.customer.acquisition_episode_id == cut_ep.episode_id
        and expire_on_or_after_landmark
    )

    if not survival_risk_set_eligible:
        return {
            "survival_risk_set_eligible": False,
            "expire_equals_landmark": expire_equals_landmark,
            "excluded_expire_exactly_on_landmark": False,
            "survival_origin_date": landmark_date,
            "observed_residual_duration_days": None,
            "effective_churn_event_indicator": None,
            "effective_event_date": None,
            "confirmation_date": None,
            "observation_cutoff_date": obs_cut,
            "effective_event_cutoff_date": eff_cut,
            "administrative_cutoff_date": obs_cut,
            # Confirmation bound is C (not C-30). Kept for schema continuity.
            "ascertainment_cutoff_date": obs_cut,
            "evaluation_horizon_end_date": h150_end,
            "censoring_reason": None,
            "outcome_quality": "not_in_risk_set",
            "unconfirmed_effective_churn_flag": False,
            "unresolved_outcome_history_flag": False,
            "zero_calendar_duration_event": False,
        }

    # Event-free follow-up in effective-event time cannot exceed eff_cut.
    horizon_censor = h150_end
    follow_up_cap = min(horizon_censor, eff_cut)

    # Hard unresolved histories (invalid expire / anchor failure). Incomplete grace
    # with a known effective expire in the residual window is handled as
    # insufficient confirmation follow-up (unconfirmed), not as event-free.
    unresolved_outcome = bool(
        full.customer.acquisition_anchor_unresolved
        or (
            full.customer.unresolved
            and full.customer.unresolved_reason
            not in {None, "incomplete_grace"}  # defensive; primary signal is status
        )
        or (
            full.customer.first_episode_status
            in {"unresolved_invalid_expire", "unresolved_no_valid_entitlement"}
        )
    )
    incomplete_grace = bool(
        acq_full is not None and acq_full.status == "incomplete_grace_at_observation_end"
    )

    # Residual window includes effective events on the landmark (calendar duration 0).
    in_residual = bool(
        full_eff is not None and landmark_date <= full_eff <= h150_end
    )
    unconfirmed = bool(
        in_residual and (full_conf is None or full_conf > obs_cut)
    )

    outcome_quality = "ok"
    censor_reason: str | None = None
    event_indicator: int | None = None
    duration_days: int | None = None
    effective_event_date: date | None = None
    confirmation_date: date | None = None

    if unresolved_outcome:
        outcome_quality = "unresolved_outcome_history"
        event_indicator = None
        duration_days = None
        censor_reason = "unresolved_outcome_history"
    elif (
        in_residual
        and full_conf is not None
        and full_conf <= obs_cut
    ):
        event_indicator = 1
        effective_event_date = full_eff
        confirmation_date = full_conf
        duration_days = (full_eff - landmark_date).days  # may be 0
        outcome_quality = "confirmed_event"
        censor_reason = None
    elif unconfirmed:
        # Conservative effective-date censoring: do not label unconfirmed event.
        # Covers E after effective_event_cutoff (confirmation after C) and
        # incomplete-grace cases still awaiting confirmation past C.
        outcome_quality = "unconfirmed_effective_churn"
        assert full_eff is not None
        censor_at = min(follow_up_cap, full_eff - timedelta(days=1))
        if censor_at <= landmark_date:
            event_indicator = None
            duration_days = None
            censor_reason = "unconfirmed_event_no_positive_followup"
            outcome_quality = "excluded_unconfirmed_boundary"
        else:
            event_indicator = 0
            duration_days = (censor_at - landmark_date).days
            censor_reason = "unconfirmed_effective_churn"
    else:
        event_indicator = 0
        censor_at = follow_up_cap
        if censor_at <= landmark_date:
            event_indicator = None
            duration_days = None
            censor_reason = "no_positive_followup"
            outcome_quality = "excluded_no_followup"
        else:
            duration_days = (censor_at - landmark_date).days
            if horizon_censor <= eff_cut:
                censor_reason = "administrative_horizon_h150"
            else:
                censor_reason = "effective_event_cutoff"
            outcome_quality = "censored_event_free"

    if duration_days is not None and duration_days < 0:
        event_indicator = None
        duration_days = None
        censor_reason = "negative_duration"
        outcome_quality = "excluded_negative_duration"

    zero_cal = bool(event_indicator == 1 and duration_days == 0)

    return {
        "survival_risk_set_eligible": True,
        "expire_equals_landmark": expire_equals_landmark,
        # Historical column: no longer an exclusion under inclusive-active eligibility.
        "excluded_expire_exactly_on_landmark": False,
        "survival_origin_date": landmark_date,
        "observed_residual_duration_days": duration_days,
        "effective_churn_event_indicator": event_indicator,
        "effective_event_date": effective_event_date,
        "confirmation_date": confirmation_date,
        "observation_cutoff_date": obs_cut,
        "effective_event_cutoff_date": eff_cut,
        "administrative_cutoff_date": obs_cut,
        "ascertainment_cutoff_date": obs_cut,
        "evaluation_horizon_end_date": h150_end,
        "censoring_reason": censor_reason,
        "outcome_quality": outcome_quality,
        "unconfirmed_effective_churn_flag": unconfirmed,
        "unresolved_outcome_history_flag": unresolved_outcome,
        "incomplete_grace_at_observation_end": incomplete_grace,
        "zero_calendar_duration_event": zero_cal,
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
    observation_cutoff: date | None = None,
) -> list[dict[str, Any]]:
    """Build one analytical record per (customer, landmark).

    Population C membership is retained regardless of lifecycle state.
    Features and risk-set eligibility use prefix replay (txn_date <= landmark).
    Monetary and survival outcomes use the approved contracts with explicit maturity.
    """
    protocol = proto or frozen_protocol(
        grace_days=grace_period_days,
        landmarks=tuple(int(x) for x in landmarks_days),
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
            observation_cutoff=observation_cutoff,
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

        mon_at_fit = protocol.monetary_label_available_at(
            acquisition_date, protocol.initial_fitting_date
        )
        mon_at_sel = protocol.monetary_label_available_at(
            acquisition_date, protocol.selection_and_final_refit_date
        )

        def survival_label_ready(obs_cut: date) -> bool | None:
            """Label usable when simulating observation through obs_cut.

            Confirmed events: confirmation_date <= obs_cut (grace applied once).
            Event-free: effective follow-up through min(H150, obs_cut - grace).
            """
            if not survival["survival_risk_set_eligible"]:
                return None
            if survival["effective_churn_event_indicator"] is None:
                return False
            eff_cut = protocol.effective_event_cutoff(obs_cut)
            if survival["effective_churn_event_indicator"] == 1:
                conf = survival["confirmation_date"]
                return conf is not None and conf <= obs_cut
            need = min(protocol.h150_end(acquisition_date), eff_cut)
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
            "monetary_label_available_at_initial_fit": mon_at_fit,
            "monetary_label_available_at_selection": mon_at_sel,
            "survival_label_available_at_initial_fit": survival_label_ready(
                protocol.initial_fitting_date
            ),
            "survival_label_available_at_selection": survival_label_ready(
                protocol.selection_and_final_refit_date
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
        if money["monetary_label_mature"]:
            row["target_observed_remaining_disjoint"] = True
        rows.append(row)

    return rows
