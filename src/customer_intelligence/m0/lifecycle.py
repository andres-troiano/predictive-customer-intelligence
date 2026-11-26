"""Provisional subscription lifecycle helpers for M0 feasibility.

These rules are explicitly non-authoritative. They exist to evaluate whether
a first-churn / reactivation reconstruction is operationally feasible, not to
implement the M1 analytical contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, Literal, Sequence


@dataclass(frozen=True)
class TxnEvent:
    """One source transaction row after provisional typing."""

    msno: str
    transaction_date: date
    membership_expire_date: date
    actual_amount_paid: int
    plan_list_price: int
    payment_plan_days: int
    is_auto_renew: int
    is_cancel: int
    source_file: str
    source_row: int

    @property
    def is_payment_candidate(self) -> bool:
        """Provisional payment-candidate rule used for M0 diagnostics only."""
        return self.actual_amount_paid > 0 and self.is_cancel == 0


@dataclass(frozen=True)
class FirstChurnAssessment:
    """Result of provisional first-churn ascertainment for one customer."""

    msno: str
    acquisition_date: date | None
    first_expire_after_acquisition: date | None
    effective_churn_date: date | None
    confirmation_date: date | None
    churn_status: Literal[
        "no_acquisition",
        "active_or_unresolved",
        "confirmed_churn",
        "right_censored_grace",
    ]
    reactivation_date: date | None
    notes: str


def sort_events(events: Sequence[TxnEvent]) -> list[TxnEvent]:
    """Order by transaction_date, then expire date, cancel flag, source row.

    Same-day ties remain only partially ordered: the source provides no time-of-day.
    This ordering is provisional and must be treated as non-authoritative.
    """
    return sorted(
        events,
        key=lambda e: (
            e.transaction_date,
            e.membership_expire_date,
            e.is_cancel,
            e.source_file,
            e.source_row,
        ),
    )


def first_payment_acquisition(events: Sequence[TxnEvent]) -> TxnEvent | None:
    """Candidate A: first observed qualifying paid subscription transaction."""
    for event in sort_events(events):
        if event.is_payment_candidate:
            return event
    return None


def assess_first_churn(
    events: Sequence[TxnEvent],
    *,
    observation_end: date,
    grace_period_days: int = 30,
) -> FirstChurnAssessment:
    """Provisional first-churn assessment under a 30-day post-expiration grace.

    Conventions (provisional, for feasibility only):
    - Time origin = first payment-candidate transaction date.
    - Maintain a current membership expiration from non-cancel rows; cancel rows
      may pull the expiration earlier (per competition examples).
    - A subsequent non-cancel transaction with transaction_date <= expire + grace
      continues the same episode and may extend expiration.
    - If the next non-cancel transaction occurs after expire + grace, the prior
      expire is a confirmed first churn (effective date = expire; confirmation =
      expire + grace), provided confirmation <= observation_end.
    - If confirmation would fall after observation_end, mark right_censored_grace.
    - Reactivation = first payment-candidate with transaction_date > confirmation.
    """
    ordered = sort_events(events)
    first = first_payment_acquisition(ordered)
    if first is None:
        return FirstChurnAssessment(
            msno=ordered[0].msno if ordered else "",
            acquisition_date=None,
            first_expire_after_acquisition=None,
            effective_churn_date=None,
            confirmation_date=None,
            churn_status="no_acquisition",
            reactivation_date=None,
            notes="No payment-candidate transaction under provisional rule.",
        )

    expire = first.membership_expire_date
    first_expire = expire
    grace = timedelta(days=grace_period_days)

    for event in ordered:
        if event.transaction_date < first.transaction_date:
            continue
        if event.source_file == first.source_file and event.source_row == first.source_row:
            continue

        if event.is_cancel == 1:
            expire = event.membership_expire_date
            continue

        # Non-cancel transaction.
        if event.transaction_date <= expire + grace:
            expire = max(expire, event.membership_expire_date)
            continue

        # Beyond grace relative to current expire => churn boundary.
        confirmation = expire + grace
        if confirmation > observation_end:
            return FirstChurnAssessment(
                msno=first.msno,
                acquisition_date=first.transaction_date,
                first_expire_after_acquisition=first_expire,
                effective_churn_date=None,
                confirmation_date=confirmation,
                churn_status="right_censored_grace",
                reactivation_date=None,
                notes="Grace period incomplete relative to observation_end.",
            )

        reactivation = None
        if event.is_payment_candidate and event.transaction_date > confirmation:
            reactivation = event.transaction_date
        else:
            for later in ordered:
                if later.is_payment_candidate and later.transaction_date > confirmation:
                    reactivation = later.transaction_date
                    break

        return FirstChurnAssessment(
            msno=first.msno,
            acquisition_date=first.transaction_date,
            first_expire_after_acquisition=first_expire,
            effective_churn_date=expire,
            confirmation_date=confirmation,
            churn_status="confirmed_churn",
            reactivation_date=reactivation,
            notes="Provisional reconstruction; same-day order non-authoritative.",
        )

    confirmation = expire + grace
    if confirmation > observation_end:
        return FirstChurnAssessment(
            msno=first.msno,
            acquisition_date=first.transaction_date,
            first_expire_after_acquisition=first_expire,
            effective_churn_date=None,
            confirmation_date=confirmation,
            churn_status="right_censored_grace",
            reactivation_date=None,
            notes="Still within/through grace at observation_end; not confirmed churn.",
        )

    # Observation continued past confirmation with no later in-grace renewal txn.
    reactivation = None
    for later in ordered:
        if later.is_payment_candidate and later.transaction_date > confirmation:
            reactivation = later.transaction_date
            break

    return FirstChurnAssessment(
        msno=first.msno,
        acquisition_date=first.transaction_date,
        first_expire_after_acquisition=first_expire,
        effective_churn_date=expire,
        confirmation_date=confirmation,
        churn_status="confirmed_churn",
        reactivation_date=reactivation,
        notes="No in-grace renewal after final expire through observation_end; provisional.",
    )


def payments_within_horizon(
    events: Iterable[TxnEvent],
    *,
    origin: date,
    horizon_days: int,
    after_date: date | None = None,
    inclusive_origin: bool = True,
) -> int:
    """Sum provisional payment-candidate amounts in [origin, origin+H] inclusive.

    If after_date is set, only payments with transaction_date > after_date count.
    """
    end = origin + timedelta(days=horizon_days)
    total = 0
    for event in events:
        if not event.is_payment_candidate:
            continue
        d = event.transaction_date
        if d < origin or d > end:
            continue
        if not inclusive_origin and d == origin:
            continue
        if after_date is not None and d <= after_date:
            continue
        total += event.actual_amount_paid
    return total
