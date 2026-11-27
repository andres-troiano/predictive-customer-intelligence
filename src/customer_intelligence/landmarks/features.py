"""Compact landmark feature extraction from observable prefixes only."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Sequence

from customer_intelligence.lifecycle.reconstruct import (
    ReconstructionResult,
    SubscriptionEvent,
    SubscriptionEpisode,
)


FEATURE_CATALOG: dict[str, dict[str, str]] = {
    "registration_to_acquisition_days": {
        "definition": "Days from registration_date to acquisition_date (Population C).",
        "source": "dim_customers.registration_to_acquisition_days",
        "availability": "Known at acquisition; constant across landmarks.",
        "null_semantics": "Null if registration date unavailable.",
        "applicability": "All Population C landmarks.",
    },
    "cum_observed_payment_amount_ntd": {
        "definition": "Sum of recorded eligible payments with acq <= txn <= landmark.",
        "source": "int_payment_events / payment-eligible subscription events",
        "availability": "transaction_date <= landmark_date",
        "null_semantics": "Never null; zero if no observed eligible payments.",
        "applicability": "All landmarks with landmark_date >= acquisition_date.",
    },
    "n_observed_payments": {
        "definition": "Count of recorded eligible payment events through landmark.",
        "source": "payment-eligible events",
        "availability": "transaction_date <= landmark_date",
        "null_semantics": "Never null; zero allowed.",
        "applicability": "All landmarks.",
    },
    "n_observed_transactions": {
        "definition": "Count of subscription events (all classes) through landmark.",
        "source": "int_subscription_events prefix",
        "availability": "transaction_date <= landmark_date",
        "null_semantics": "Never null.",
        "applicability": "All landmarks.",
    },
    "last_eligible_payment_amount_ntd": {
        "definition": "actual_amount_paid of the latest eligible payment on or before landmark.",
        "source": "payment-eligible events",
        "availability": "transaction_date <= landmark_date",
        "null_semantics": "Null if no eligible payment yet (should not occur post-acquisition).",
        "applicability": "All landmarks.",
    },
    "mean_eligible_payment_amount_ntd": {
        "definition": "Mean actual_amount_paid among eligible payments through landmark.",
        "source": "payment-eligible events",
        "availability": "transaction_date <= landmark_date",
        "null_semantics": "Null if no eligible payments.",
        "applicability": "All landmarks.",
    },
    "days_since_last_payment": {
        "definition": "landmark_date - latest eligible payment date.",
        "source": "payment-eligible events",
        "availability": "Known at landmark if a prior payment exists.",
        "null_semantics": "Null if no eligible payment on/before landmark.",
        "applicability": "All landmarks.",
    },
    "days_since_last_transaction": {
        "definition": "landmark_date - latest subscription event date.",
        "source": "subscription events prefix",
        "availability": "Known at landmark if any prior event exists.",
        "null_semantics": "Null if no events on/before landmark.",
        "applicability": "All landmarks.",
    },
    "observable_plan_days": {
        "definition": "payment_plan_days from the latest unambiguous entitlement update in the acquisition episode on/before landmark.",
        "source": "prefix entitlement-valid events in acquisition episode",
        "availability": "As of landmark; null when same-day plan ambiguity blocks assignment.",
        "null_semantics": "Null if no valid update or same-day conflicting plan_days.",
        "applicability": "Primarily active first-episode customers.",
    },
    "observable_plan_list_price": {
        "definition": "plan_list_price paired with observable_plan_days when unambiguous.",
        "source": "same as observable_plan_days",
        "availability": "As of landmark",
        "null_semantics": "Null when plan days unavailable or ambiguous.",
        "applicability": "Same as observable_plan_days.",
    },
    "observable_is_auto_renew": {
        "definition": "is_auto_renew from the same unambiguous latest entitlement update.",
        "source": "same as observable_plan_days",
        "availability": "As of landmark",
        "null_semantics": "Null when plan attributes unavailable/ambiguous.",
        "applicability": "Same as observable_plan_days.",
    },
    "n_cancel_events_observed": {
        "definition": "Count of is_cancel=1 events on/before landmark.",
        "source": "subscription events prefix",
        "availability": "transaction_date <= landmark_date",
        "null_semantics": "Never null.",
        "applicability": "All landmarks.",
    },
    "n_renewal_like_events_observed": {
        "definition": "Count of non-cancel entitlement-valid events after acquisition through landmark.",
        "source": "subscription events prefix",
        "availability": "transaction_date <= landmark_date",
        "null_semantics": "Never null.",
        "applicability": "All landmarks.",
    },
    "had_observable_plan_change": {
        "definition": "True if >=2 distinct payment_plan_days among unambiguous entitlement updates in acquisition episode through landmark.",
        "source": "prefix entitlement-valid non-ambiguous day updates",
        "availability": "As of landmark",
        "null_semantics": "False when fewer than two distinct observed plan days.",
        "applicability": "All landmarks.",
    },
    "landmark_lifecycle_state": {
        "definition": "Acquisition-anchored observable state at landmark (active/in_grace/...).",
        "source": "prefix reconstruct + observable_state_at",
        "availability": "End-of-day at landmark using events with txn <= landmark.",
        "null_semantics": "Never null when landmark within observation; may be beyond_observation_end.",
        "applicability": "All landmarks.",
    },
    "remaining_entitlement_days": {
        "definition": "acquisition-episode last_expire - landmark when observably active in that episode; else null.",
        "source": "prefix reconstruct acquisition episode",
        "availability": "As of landmark",
        "null_semantics": "Null if not active first-acquisition-episode or expire missing.",
        "applicability": "Active first-episode customers.",
    },
    "n_historical_episodes_before_acquisition": {
        "definition": "Count of reconstructed episodes with start_date < acquisition_date in the prefix.",
        "source": "prefix reconstruct episodes",
        "availability": "As of landmark",
        "null_semantics": "Never null; zero if none.",
        "applicability": "All landmarks.",
    },
    "prefix_n_same_day_multi_event_days": {
        "definition": "Number of calendar days with >1 event in the observable prefix.",
        "source": "prefix events",
        "availability": "As of landmark",
        "null_semantics": "Never null.",
        "applicability": "All landmarks.",
    },
    "prefix_n_ignored_invalid_events": {
        "definition": "Ignored invalid-expire events counted in the prefix reconstruct.",
        "source": "prefix CustomerLifecycle.n_ignored_invalid_events",
        "availability": "As of landmark",
        "null_semantics": "Never null.",
        "applicability": "All landmarks.",
    },
    "prefix_acquisition_anchor_unresolved": {
        "definition": "Whether paid-acquisition entitlement is unresolved using the prefix only.",
        "source": "prefix CustomerLifecycle.acquisition_anchor_unresolved",
        "availability": "As of landmark",
        "null_semantics": "Never null (boolean).",
        "applicability": "All landmarks.",
    },
}


@dataclass(frozen=True)
class ObservablePlan:
    plan_days: int | None
    plan_list_price: int | None
    is_auto_renew: int | None
    ambiguous: bool
    distinct_plan_days_seen: int


def _acquisition_episode(
    result: ReconstructionResult,
) -> SubscriptionEpisode | None:
    acq_id = result.customer.acquisition_episode_id
    if acq_id is None:
        return None
    for ep in result.episodes:
        if ep.episode_id == acq_id:
            return ep
    return None


def _events_on_day(events: Sequence[SubscriptionEvent], d: date) -> list[SubscriptionEvent]:
    return [e for e in events if e.transaction_date == d]


def observable_plan_from_prefix(
    prefix_events: Sequence[SubscriptionEvent],
    *,
    acquisition_date: date,
    acquisition_episode: SubscriptionEpisode | None,
) -> ObservablePlan:
    """Latest unambiguous plan attributes for the acquisition episode.

    Same-day conflicting payment_plan_days on the latest update day => null / ambiguous.
    Cancels that adjust expire are included when entitlement_valid.
    """
    if acquisition_episode is None:
        return ObservablePlan(None, None, None, False, 0)

    # Approximate episode membership in the prefix: events from episode start through
    # landmark that are entitlement-valid, excluding earlier historical episodes by
    # requiring transaction_date >= episode_start_date.
    ep_start = acquisition_episode.episode_start_date
    candidates = [
        e
        for e in prefix_events
        if e.entitlement_valid
        and e.transaction_date >= ep_start
        and e.transaction_date >= acquisition_date
    ]
    if not candidates:
        # Fall back to acquisition-day payment-eligible events.
        candidates = [
            e
            for e in prefix_events
            if e.entitlement_valid
            and e.is_payment_eligible
            and e.transaction_date == acquisition_date
        ]
    if not candidates:
        return ObservablePlan(None, None, None, False, 0)

    last_day = max(e.transaction_date for e in candidates)
    day_events = _events_on_day(candidates, last_day)
    plan_days_set = {e.payment_plan_days for e in day_events}
    distinct_all = {e.payment_plan_days for e in candidates}
    if len(plan_days_set) != 1:
        return ObservablePlan(None, None, None, True, len(distinct_all))

    # Prefer non-cancel initiating event on that day if present; else any.
    preferred = [e for e in day_events if e.can_initiate_episode] or day_events
    # If multiple preferred with same plan_days but differing price/auto_renew, keep
    # plan_days and null the secondary attributes when they conflict.
    prices = {e.plan_list_price for e in preferred}
    autos = {e.is_auto_renew for e in preferred}
    chosen = preferred[-1]
    return ObservablePlan(
        plan_days=chosen.payment_plan_days,
        plan_list_price=chosen.plan_list_price if len(prices) == 1 else None,
        is_auto_renew=chosen.is_auto_renew if len(autos) == 1 else None,
        ambiguous=False,
        distinct_plan_days_seen=len(distinct_all),
    )


def extract_landmark_features(
    *,
    prefix_events: Sequence[SubscriptionEvent],
    cut: ReconstructionResult,
    acquisition_date: date,
    landmark_date: date,
    landmark_state: str,
    registration_to_acquisition_days: int | None,
) -> dict[str, Any]:
    """Build the compact M1.C feature dict from information available at landmark."""
    pays = [
        e
        for e in prefix_events
        if e.is_payment_eligible and acquisition_date <= e.transaction_date <= landmark_date
    ]
    amounts = [e.actual_amount_paid for e in pays]
    last_pay_date = max((e.transaction_date for e in pays), default=None)
    last_txn_date = max((e.transaction_date for e in prefix_events), default=None)
    acq_ep = _acquisition_episode(cut)
    plan = observable_plan_from_prefix(
        prefix_events,
        acquisition_date=acquisition_date,
        acquisition_episode=acq_ep,
    )

    n_cancel = sum(1 for e in prefix_events if e.is_cancel == 1)
    n_renewal_like = sum(
        1
        for e in prefix_events
        if e.can_initiate_episode and e.transaction_date > acquisition_date
    )

    remaining_entitlement_days: int | None = None
    if (
        landmark_state == "active"
        and acq_ep is not None
        and acq_ep.last_expire_date is not None
        and cut.customer.acquisition_episode_id == acq_ep.episode_id
    ):
        remaining_entitlement_days = (acq_ep.last_expire_date - landmark_date).days

    n_hist = sum(
        1 for ep in cut.episodes if ep.episode_start_date < acquisition_date
    )

    return {
        "registration_to_acquisition_days": registration_to_acquisition_days,
        "cum_observed_payment_amount_ntd": int(sum(amounts)) if amounts else 0,
        "n_observed_payments": len(pays),
        "n_observed_transactions": len(prefix_events),
        "last_eligible_payment_amount_ntd": amounts[-1] if amounts else None,
        "mean_eligible_payment_amount_ntd": (
            float(sum(amounts)) / len(amounts) if amounts else None
        ),
        "days_since_last_payment": (
            (landmark_date - last_pay_date).days if last_pay_date is not None else None
        ),
        "days_since_last_transaction": (
            (landmark_date - last_txn_date).days if last_txn_date is not None else None
        ),
        "observable_plan_days": plan.plan_days,
        "observable_plan_list_price": plan.plan_list_price,
        "observable_is_auto_renew": plan.is_auto_renew,
        "observable_plan_ambiguous": plan.ambiguous,
        "n_cancel_events_observed": n_cancel,
        "n_renewal_like_events_observed": n_renewal_like,
        "had_observable_plan_change": plan.distinct_plan_days_seen >= 2,
        "landmark_lifecycle_state": landmark_state,
        "remaining_entitlement_days": remaining_entitlement_days,
        "n_historical_episodes_before_acquisition": n_hist,
        "prefix_n_same_day_multi_event_days": cut.customer.n_same_day_multi_event_days,
        "prefix_n_ignored_invalid_events": cut.customer.n_ignored_invalid_events,
        "prefix_acquisition_anchor_unresolved": cut.customer.acquisition_anchor_unresolved,
    }
