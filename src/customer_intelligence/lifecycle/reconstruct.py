"""Deterministic subscription lifecycle reconstruction (M1.B).

Stateful logic is implemented in Python for testability. Monetary eligibility
and Population C membership are inputs from M1.A and are never redefined here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from typing import Literal, Sequence


class SameDayPolicy(str, Enum):
    """Deterministic same-day ordering policies (not true chronology)."""

    CANCEL_BEFORE_RENEW = "cancel_before_renew"
    RENEW_BEFORE_CANCEL = "renew_before_cancel"


EpisodeStatus = Literal[
    "active_at_observation_end",
    "incomplete_grace_at_observation_end",
    "confirmed_churn",
    "unresolved_invalid_expire",
    "unresolved_no_valid_entitlement",
]

LandmarkState = Literal[
    "active",
    "in_grace",
    "confirmed_churned",
    "reactivated",
    "pre_acquisition",
    "unresolved",
    "no_episode",
]


@dataclass(frozen=True)
class SubscriptionEvent:
    """One deduplicated transaction considered as a subscription event."""

    msno: str
    transaction_date: date
    membership_expire_date: date | None
    actual_amount_paid: int
    plan_list_price: int
    payment_plan_days: int
    is_auto_renew: int
    is_cancel: int
    source_file: str
    representative_source_row_number: int
    is_payment_eligible: bool
    expire_parse_failed: bool = False
    expire_before_transaction: bool = False
    expire_out_of_bounds: bool = False

    @property
    def entitlement_valid(self) -> bool:
        """Whether this event may update entitlement under the M1.B contract."""
        if self.membership_expire_date is None or self.expire_parse_failed:
            return False
        if self.expire_before_transaction:
            return False
        if self.expire_out_of_bounds:
            return False
        return True


@dataclass
class EntitlementInterval:
    msno: str
    episode_id: int
    interval_id: int
    start_date: date
    end_date: date
    is_cancel_adjustment: bool
    causing_event_date: date
    causing_source_file: str
    causing_source_row: int
    causing_is_cancel: int
    causing_amount: int


@dataclass
class SubscriptionEpisode:
    msno: str
    episode_id: int
    episode_start_date: date
    last_expire_date: date | None
    effective_churn_date: date | None
    confirmation_date: date | None
    reactivation_date: date | None
    status: EpisodeStatus
    n_events: int
    n_entitlement_updates: int
    n_cancels: int
    n_zero_payment_updates: int
    n_invalid_expire_events: int
    starts_with_payment_eligible: bool
    same_day_multi_event: bool
    quality_flags: str


@dataclass
class CustomerLifecycle:
    msno: str
    acquisition_date: date | None
    n_episodes: int
    first_episode_id: int | None
    first_paid_episode_id: int | None
    first_episode_status: EpisodeStatus | None
    first_effective_churn_date: date | None
    first_confirmation_date: date | None
    first_reactivation_date: date | None
    had_pre_acquisition_entitlement: bool
    unresolved: bool
    unresolved_reason: str | None
    n_same_day_multi_event_days: int
    ordering_sensitive_flag: bool


@dataclass
class ReconstructionResult:
    msno: str
    events_ordered: list[SubscriptionEvent]
    intervals: list[EntitlementInterval]
    episodes: list[SubscriptionEpisode]
    customer: CustomerLifecycle
    same_day_policy: SameDayPolicy
    landmark_states: dict[int, LandmarkState] | None = None


def _grace_deadline(expire: date, grace_days: int) -> date:
    return expire + timedelta(days=grace_days)


def sort_events(
    events: Sequence[SubscriptionEvent],
    policy: SameDayPolicy,
) -> list[SubscriptionEvent]:
    """Order events for reconstruction.

    Documented limitation: no intra-day timestamps exist. Ordering is a
    deterministic project policy for end-of-day state resolution only.
    """
    # For cancel_before_renew: process cancels first (lower sort key for is_cancel=1).
    if policy == SameDayPolicy.CANCEL_BEFORE_RENEW:
        def cancel_key(e: SubscriptionEvent) -> int:
            return 0 if e.is_cancel == 1 else 1
    else:
        def cancel_key(e: SubscriptionEvent) -> int:
            return 0 if e.is_cancel == 0 else 1

    return sorted(
        events,
        key=lambda e: (
            e.transaction_date,
            cancel_key(e),
            e.membership_expire_date or date.max,
            -e.payment_plan_days,
            -e.actual_amount_paid,
            e.source_file,
            e.representative_source_row_number,
        ),
    )


def _close_episode(
    *,
    msno: str,
    episode_id: int,
    episode_start: date,
    last_expire: date | None,
    status: EpisodeStatus,
    effective_churn: date | None,
    confirmation: date | None,
    reactivation: date | None,
    counters: dict[str, int],
    starts_with_payment: bool,
    same_day_multi: bool,
    quality_flags: list[str],
) -> SubscriptionEpisode:
    return SubscriptionEpisode(
        msno=msno,
        episode_id=episode_id,
        episode_start_date=episode_start,
        last_expire_date=last_expire,
        effective_churn_date=effective_churn,
        confirmation_date=confirmation,
        reactivation_date=reactivation,
        status=status,
        n_events=counters["n_events"],
        n_entitlement_updates=counters["n_entitlement_updates"],
        n_cancels=counters["n_cancels"],
        n_zero_payment_updates=counters["n_zero_payment_updates"],
        n_invalid_expire_events=counters["n_invalid_expire_events"],
        starts_with_payment_eligible=starts_with_payment,
        same_day_multi_event=same_day_multi,
        quality_flags="|".join(quality_flags) if quality_flags else "",
    )


def reconstruct_customer(
    events: Sequence[SubscriptionEvent],
    *,
    observation_end: date,
    grace_period_days: int = 30,
    same_day_policy: SameDayPolicy = SameDayPolicy.CANCEL_BEFORE_RENEW,
    acquisition_date: date | None = None,
    as_of: date | None = None,
    landmark_offsets: Sequence[int] | None = None,
    store_intervals: bool = True,
) -> ReconstructionResult:
    """Reconstruct entitlement intervals and episodes for one customer.

    Parameters
    ----------
    as_of:
        If set, only events with transaction_date <= as_of are used. This is
        the information set for historical observable state. Retrospective
        outcomes that require follow-up beyond as_of are marked incomplete.
    """
    if not events:
        empty_customer = CustomerLifecycle(
            msno="",
            acquisition_date=acquisition_date,
            n_episodes=0,
            first_episode_id=None,
            first_paid_episode_id=None,
            first_episode_status=None,
            first_effective_churn_date=None,
            first_confirmation_date=None,
            first_reactivation_date=None,
            had_pre_acquisition_entitlement=False,
            unresolved=True,
            unresolved_reason="no_events",
            n_same_day_multi_event_days=0,
            ordering_sensitive_flag=False,
        )
        return ReconstructionResult(
            msno="",
            events_ordered=[],
            intervals=[],
            episodes=[],
            customer=empty_customer,
            same_day_policy=same_day_policy,
        )

    msno = events[0].msno
    effective_obs_end = min(observation_end, as_of) if as_of is not None else observation_end
    filtered = [e for e in events if as_of is None or e.transaction_date <= as_of]
    ordered = sort_events(filtered, same_day_policy)

    # Same-day multi-event days (distinct events after ordering input).
    day_counts: dict[date, int] = {}
    for e in ordered:
        day_counts[e.transaction_date] = day_counts.get(e.transaction_date, 0) + 1
    same_day_multi_days = {d for d, c in day_counts.items() if c > 1}
    n_same_day_multi = len(same_day_multi_days)

    intervals: list[EntitlementInterval] = []
    episodes: list[SubscriptionEpisode] = []

    episode_id = 0
    interval_id = 0
    in_episode = False
    episode_start: date | None = None
    current_expire: date | None = None
    starts_with_payment = False
    episode_same_day = False
    quality: list[str] = []
    counters = {
        "n_events": 0,
        "n_entitlement_updates": 0,
        "n_cancels": 0,
        "n_zero_payment_updates": 0,
        "n_invalid_expire_events": 0,
    }
    had_pre_acq_entitlement = False
    unresolved_invalid = False

    def reset_counters() -> None:
        counters.update(
            {
                "n_events": 0,
                "n_entitlement_updates": 0,
                "n_cancels": 0,
                "n_zero_payment_updates": 0,
                "n_invalid_expire_events": 0,
            }
        )

    def start_episode(e: SubscriptionEvent) -> None:
        nonlocal episode_id, in_episode, episode_start, current_expire
        nonlocal starts_with_payment, episode_same_day, quality
        episode_id += 1
        in_episode = True
        episode_start = e.transaction_date
        current_expire = e.membership_expire_date
        starts_with_payment = e.is_payment_eligible
        episode_same_day = e.transaction_date in same_day_multi_days
        quality = []
        reset_counters()
        counters["n_events"] = 1
        counters["n_entitlement_updates"] = 1
        if e.is_cancel == 1:
            counters["n_cancels"] = 1
        if e.is_cancel == 0 and e.actual_amount_paid == 0:
            counters["n_zero_payment_updates"] = 1
        _append_interval(e, is_cancel_adjustment=(e.is_cancel == 1))

    def _append_interval(e: SubscriptionEvent, *, is_cancel_adjustment: bool) -> None:
        nonlocal interval_id
        assert episode_start is not None
        assert e.membership_expire_date is not None
        # Interval of entitlement attributable to this update:
        # starts on the transaction date (or previous expire+1 when extending —
        # we store the expire horizon after this event as end_date, with start
        # = max(transaction_date, previous_interval_end) handled by consumers
        # via last_expire tracking. Here: [txn_date, expire_date] for the
        # entitlement coverage claimed after the event.
        start = e.transaction_date
        end = e.membership_expire_date
        if end < start:
            quality.append("interval_end_before_start")
            return
        interval_id += 1
        intervals.append(
            EntitlementInterval(
                msno=msno,
                episode_id=episode_id,
                interval_id=interval_id,
                start_date=start,
                end_date=end,
                is_cancel_adjustment=is_cancel_adjustment,
                causing_event_date=e.transaction_date,
                causing_source_file=e.source_file,
                causing_source_row=e.representative_source_row_number,
                causing_is_cancel=e.is_cancel,
                causing_amount=e.actual_amount_paid,
            )
        )

    def close_current(
        *,
        status: EpisodeStatus,
        effective_churn: date | None,
        confirmation: date | None,
        reactivation: date | None,
    ) -> None:
        nonlocal in_episode, episode_start, current_expire
        assert episode_start is not None
        episodes.append(
            _close_episode(
                msno=msno,
                episode_id=episode_id,
                episode_start=episode_start,
                last_expire=current_expire,
                status=status,
                effective_churn=effective_churn,
                confirmation=confirmation,
                reactivation=reactivation,
                counters=dict(counters),
                starts_with_payment=starts_with_payment,
                same_day_multi=episode_same_day,
                quality_flags=list(quality),
            )
        )
        in_episode = False
        episode_start = None
        current_expire = None

    for e in ordered:
        if acquisition_date is not None and e.transaction_date < acquisition_date:
            if e.entitlement_valid:
                had_pre_acq_entitlement = True

        if not e.entitlement_valid:
            if in_episode:
                counters["n_events"] += 1
                counters["n_invalid_expire_events"] += 1
                quality.append("invalid_expire_event")
            else:
                unresolved_invalid = unresolved_invalid or True
            continue

        assert e.membership_expire_date is not None

        # If currently in an episode and this event is beyond grace, close prior.
        if in_episode and current_expire is not None:
            deadline = _grace_deadline(current_expire, grace_period_days)
            if e.transaction_date > deadline:
                confirmation = deadline
                if confirmation > effective_obs_end:
                    # Event exists after what would be confirmation, but
                    # confirmation itself is after information cutoff — treat
                    # prior episode as incomplete at cutoff, and ignore that we
                    # "saw" a later event only when as_of is None.
                    if as_of is not None and confirmation > as_of:
                        close_current(
                            status="incomplete_grace_at_observation_end",
                            effective_churn=None,
                            confirmation=confirmation,
                            reactivation=None,
                        )
                        # Do not start a new episode from a post-cutoff confirmation
                        # path when as_of blocks ascertainment; still allow the
                        # current event to start a new episode if it is on/before as_of.
                        start_episode(e)
                        continue
                    # Full observation: confirmation after admin end without a
                    # later event would be incomplete; but we have a later event,
                    # so confirmation is ascertainable from the gap itself.
                close_current(
                    status="confirmed_churn",
                    effective_churn=current_expire,
                    confirmation=confirmation,
                    reactivation=e.transaction_date,
                )
                start_episode(e)
                continue

        if not in_episode:
            start_episode(e)
            continue

        # Same episode update.
        counters["n_events"] += 1
        if e.transaction_date in same_day_multi_days:
            episode_same_day = True
        if e.is_cancel == 1:
            counters["n_cancels"] += 1
            counters["n_entitlement_updates"] += 1
            # Cancellation sets/adjusts expiration to the cancel row's expire.
            current_expire = e.membership_expire_date
            _append_interval(e, is_cancel_adjustment=True)
        else:
            counters["n_entitlement_updates"] += 1
            if e.actual_amount_paid == 0:
                counters["n_zero_payment_updates"] += 1
            # Non-cancel renewal/extension: take the later expiration.
            assert current_expire is not None
            current_expire = max(current_expire, e.membership_expire_date)
            _append_interval(e, is_cancel_adjustment=False)

    # Finalize open episode against observation/as_of end.
    if in_episode:
        assert current_expire is not None
        assert episode_start is not None
        confirmation = _grace_deadline(current_expire, grace_period_days)
        if current_expire > effective_obs_end:
            close_current(
                status="active_at_observation_end",
                effective_churn=None,
                confirmation=None,
                reactivation=None,
            )
        elif confirmation > effective_obs_end:
            close_current(
                status="incomplete_grace_at_observation_end",
                effective_churn=None,
                confirmation=confirmation,
                reactivation=None,
            )
        else:
            close_current(
                status="confirmed_churn",
                effective_churn=current_expire,
                confirmation=confirmation,
                reactivation=None,
            )

    if not episodes and unresolved_invalid:
        # Customer had events but none produced a valid entitlement episode.
        episodes.append(
            SubscriptionEpisode(
                msno=msno,
                episode_id=1,
                episode_start_date=ordered[0].transaction_date,
                last_expire_date=None,
                effective_churn_date=None,
                confirmation_date=None,
                reactivation_date=None,
                status="unresolved_invalid_expire",
                n_events=len(ordered),
                n_entitlement_updates=0,
                n_cancels=sum(1 for e in ordered if e.is_cancel == 1),
                n_zero_payment_updates=0,
                n_invalid_expire_events=sum(1 for e in ordered if not e.entitlement_valid),
                starts_with_payment_eligible=False,
                same_day_multi_event=n_same_day_multi > 0,
                quality_flags="no_valid_entitlement_event",
            )
        )

    first_paid_episode_id = None
    if acquisition_date is not None and episodes:
        # Episode covering acquisition: latest episode that started on or before
        # the acquisition date (may include pre-acquisition free entitlement).
        covering = [ep for ep in episodes if ep.episode_start_date <= acquisition_date]
        if covering:
            first_paid_episode_id = covering[-1].episode_id
        else:
            # Acquisition starts a brand-new episode recorded at/after acquisition.
            after = [ep for ep in episodes if ep.episode_start_date >= acquisition_date]
            if after:
                first_paid_episode_id = after[0].episode_id

    first = episodes[0] if episodes else None
    # Prefer the first paid episode for first-churn fields when acquisition known.
    first_paid = None
    if first_paid_episode_id is not None:
        first_paid = next(ep for ep in episodes if ep.episode_id == first_paid_episode_id)
    focus = first_paid or first

    unresolved = False
    unresolved_reason = None
    if not episodes:
        unresolved = True
        unresolved_reason = "unresolved_no_valid_entitlement"
    elif focus is not None and focus.status in {
        "unresolved_invalid_expire",
        "unresolved_no_valid_entitlement",
    }:
        unresolved = True
        unresolved_reason = focus.status

    customer = CustomerLifecycle(
        msno=msno,
        acquisition_date=acquisition_date,
        n_episodes=len(
            [ep for ep in episodes if ep.status != "unresolved_invalid_expire"]
        )
        if any(ep.status != "unresolved_invalid_expire" for ep in episodes)
        else len(episodes),
        first_episode_id=first.episode_id if first else None,
        first_paid_episode_id=first_paid_episode_id,
        first_episode_status=focus.status if focus else None,
        first_effective_churn_date=focus.effective_churn_date if focus else None,
        first_confirmation_date=focus.confirmation_date if focus else None,
        first_reactivation_date=focus.reactivation_date if focus else None,
        had_pre_acquisition_entitlement=had_pre_acq_entitlement,
        unresolved=unresolved,
        unresolved_reason=unresolved_reason,
        n_same_day_multi_event_days=n_same_day_multi,
        ordering_sensitive_flag=False,  # filled by sensitivity pass
    )

    landmark_states: dict[int, LandmarkState] | None = None
    if landmark_offsets and acquisition_date is not None and as_of is None:
        landmark_states = {}
        for L in landmark_offsets:
            cut_date = acquisition_date + timedelta(days=int(L))
            if cut_date > observation_end:
                landmark_states[int(L)] = "no_episode"
                continue
            cut = reconstruct_customer(
                events,
                observation_end=observation_end,
                grace_period_days=grace_period_days,
                same_day_policy=same_day_policy,
                acquisition_date=acquisition_date,
                as_of=cut_date,
                store_intervals=False,
            )
            landmark_states[int(L)] = observable_state_at(
                cut, as_of=cut_date, grace_period_days=grace_period_days
            )

    return ReconstructionResult(
        msno=msno,
        events_ordered=ordered,
        intervals=intervals if store_intervals else [],
        episodes=episodes,
        customer=customer,
        same_day_policy=same_day_policy,
        landmark_states=landmark_states,
    )


def observable_state_at(
    result: ReconstructionResult,
    *,
    as_of: date,
    grace_period_days: int = 30,
) -> LandmarkState:
    """Derive observable lifecycle state at as_of from a cutoff-aware result.

    Expects `result` to have been produced with the same as_of (prefix replay).
    """
    if not result.episodes:
        return "no_episode"
    # Find episode that contains as_of under contemporaneous information.
    for ep in result.episodes:
        if ep.episode_start_date > as_of:
            continue
        if ep.status == "unresolved_invalid_expire":
            return "unresolved"
        last_expire = ep.last_expire_date
        if last_expire is None:
            return "unresolved"
        if as_of <= last_expire:
            return "active"
        deadline = _grace_deadline(last_expire, grace_period_days)
        if as_of <= deadline:
            return "in_grace"
        # Past confirmation under the information set.
        if ep.reactivation_date is not None and ep.reactivation_date <= as_of:
            return "reactivated"
        if ep.status == "confirmed_churn" and ep.confirmation_date is not None:
            if ep.confirmation_date <= as_of:
                return "confirmed_churned"
        # Incomplete grace relative to cutoff.
        if ep.status == "incomplete_grace_at_observation_end":
            return "in_grace"
        if ep.status == "active_at_observation_end":
            return "active"
        return "confirmed_churned"
    return "no_episode"


def compare_ordering_sensitivity(
    events: Sequence[SubscriptionEvent],
    *,
    observation_end: date,
    grace_period_days: int = 30,
    acquisition_date: date | None = None,
) -> dict[str, object]:
    """Bounded sensitivity: primary vs alternative same-day policy."""
    primary = reconstruct_customer(
        events,
        observation_end=observation_end,
        grace_period_days=grace_period_days,
        same_day_policy=SameDayPolicy.CANCEL_BEFORE_RENEW,
        acquisition_date=acquisition_date,
    )
    alt = reconstruct_customer(
        events,
        observation_end=observation_end,
        grace_period_days=grace_period_days,
        same_day_policy=SameDayPolicy.RENEW_BEFORE_CANCEL,
        acquisition_date=acquisition_date,
    )

    def episode_sig(episodes: Sequence[SubscriptionEpisode]) -> tuple:
        return tuple(
            (
                ep.episode_start_date,
                ep.last_expire_date,
                ep.effective_churn_date,
                ep.confirmation_date,
                ep.status,
            )
            for ep in episodes
        )

    changed = episode_sig(primary.episodes) != episode_sig(alt.episodes)
    primary.customer.ordering_sensitive_flag = changed
    return {
        "changed": changed,
        "primary": primary,
        "alternative": alt,
        "primary_n_episodes": len(primary.episodes),
        "alternative_n_episodes": len(alt.episodes),
        "primary_first_status": primary.customer.first_episode_status,
        "alternative_first_status": alt.customer.first_episode_status,
        "primary_first_churn": primary.customer.first_effective_churn_date,
        "alternative_first_churn": alt.customer.first_effective_churn_date,
    }
