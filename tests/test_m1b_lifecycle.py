"""Synthetic tests for M1.B lifecycle reconstruction."""

from __future__ import annotations

from datetime import date, timedelta

from customer_intelligence.lifecycle.reconstruct import (
    SameDayPolicy,
    SubscriptionEvent,
    compare_ordering_sensitivity,
    observable_state_at,
    reconstruct_customer,
)


def _e(
    msno: str,
    txn: str,
    expire: str,
    *,
    amount: int = 149,
    cancel: int = 0,
    plan_days: int = 30,
    row: int = 1,
    payment: bool | None = None,
    expire_before: bool = False,
    out_of_bounds: bool = False,
) -> SubscriptionEvent:
    exp = date.fromisoformat(expire)
    td = date.fromisoformat(txn)
    is_pay = (amount > 0 and cancel == 0) if payment is None else payment
    return SubscriptionEvent(
        msno=msno,
        transaction_date=td,
        membership_expire_date=exp,
        actual_amount_paid=amount,
        plan_list_price=amount if amount > 0 else 149,
        payment_plan_days=plan_days,
        is_auto_renew=1,
        is_cancel=cancel,
        source_file="synthetic",
        representative_source_row_number=row,
        is_payment_eligible=is_pay,
        expire_before_transaction=expire_before or exp < td,
        expire_out_of_bounds=out_of_bounds,
    )


OBS = date(2017, 3, 31)


def test_regular_monthly_renewal_then_confirmed_churn():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-01-31", "2016-03-01", row=2),
        _e("u", "2016-03-01", "2016-03-31", row=3),
    ]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 1, 1))
    assert len(r.episodes) == 1
    assert r.episodes[0].status == "confirmed_churn"
    assert r.episodes[0].effective_churn_date == date(2016, 3, 31)
    assert r.episodes[0].confirmation_date == date(2016, 4, 30)


def test_advance_renewal_extends_expire():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-01-20", "2016-02-28", row=2),  # advance renew
    ]
    r = reconstruct_customer(events, observation_end=OBS)
    assert len(r.episodes) == 1
    assert r.episodes[0].last_expire_date == date(2016, 2, 28)


def test_renewal_during_grace_continues_episode():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-02-20", "2016-03-21", row=2),  # 20 days after expire
    ]
    r = reconstruct_customer(events, observation_end=date(2016, 6, 1))
    assert len(r.episodes) == 1
    assert r.episodes[0].effective_churn_date == date(2016, 3, 21)


def test_renewal_exactly_at_grace_boundary_continues():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-03-01", "2016-03-31", row=2),  # expire+30 inclusive
    ]
    r = reconstruct_customer(events, observation_end=date(2016, 6, 1))
    assert len(r.episodes) == 1
    assert r.episodes[0].last_expire_date == date(2016, 3, 31)


def test_renewal_after_grace_starts_new_episode():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-03-02", "2016-04-01", row=2),  # day after grace
    ]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 1, 1))
    assert len(r.episodes) == 2
    assert r.episodes[0].status == "confirmed_churn"
    assert r.episodes[0].effective_churn_date == date(2016, 1, 31)
    assert r.episodes[0].confirmation_date == date(2016, 3, 1)
    assert r.episodes[0].reactivation_date == date(2016, 3, 2)
    assert r.episodes[1].episode_start_date == date(2016, 3, 2)


def test_cancellation_shortens_entitlement():
    events = [
        _e("u", "2016-01-01", "2016-03-01", row=1),
        _e("u", "2016-01-15", "2016-01-20", amount=0, cancel=1, row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].last_expire_date == date(2016, 1, 20)
    assert r.episodes[0].n_cancels == 1


def test_same_day_cancel_and_renew_primary_policy():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-01-31", "2016-01-31", amount=0, cancel=1, row=2),
        _e("u", "2016-01-31", "2016-03-01", amount=149, cancel=0, row=3),
    ]
    r = reconstruct_customer(
        events,
        observation_end=OBS,
        same_day_policy=SameDayPolicy.CANCEL_BEFORE_RENEW,
    )
    assert len(r.episodes) == 1
    assert r.episodes[0].last_expire_date == date(2016, 3, 1)


def test_valid_zero_payment_renewal_extends_entitlement():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-01-31", "2016-03-01", amount=0, cancel=0, row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].last_expire_date == date(2016, 3, 1)
    assert r.episodes[0].n_zero_payment_updates >= 1


def test_multiple_distinct_same_day_payments_kept_in_one_episode():
    events = [
        _e("u", "2016-01-01", "2016-01-31", amount=149, plan_days=30, row=1),
        _e("u", "2016-01-01", "2016-07-01", amount=799, plan_days=180, row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 1, 1))
    assert len(r.episodes) == 1
    assert r.episodes[0].last_expire_date == date(2016, 7, 1)
    assert r.customer.n_same_day_multi_event_days == 1


def test_prepaid_long_duration_plan():
    events = [_e("u", "2016-01-01", "2017-06-01", amount=1788, plan_days=365, row=1)]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].status == "active_at_observation_end"
    assert r.episodes[0].last_expire_date == date(2017, 6, 1)


def test_invalid_expiration_does_not_fabricate_entitlement():
    events = [
        _e("u", "2016-01-01", "2015-12-01", row=1, expire_before=True),
        _e("u", "2016-02-01", "2016-03-01", row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 2, 1))
    assert len(r.episodes) == 1
    assert r.episodes[0].episode_start_date == date(2016, 2, 1)


def test_pre_acquisition_entitlement_flagged():
    events = [
        _e("u", "2015-12-01", "2015-12-31", amount=0, row=1),  # free before paid acq
        _e("u", "2016-01-10", "2016-02-09", row=2),
    ]
    r = reconstruct_customer(
        events, observation_end=OBS, acquisition_date=date(2016, 1, 10)
    )
    assert r.customer.had_pre_acquisition_entitlement is True
    assert r.customer.first_paid_episode_id is not None


def test_churn_effective_precedes_confirmation():
    events = [_e("u", "2016-01-01", "2016-01-31", row=1)]
    r = reconstruct_customer(events, observation_end=date(2016, 6, 1))
    assert r.episodes[0].effective_churn_date == date(2016, 1, 31)
    assert r.episodes[0].confirmation_date == date(2016, 3, 1)
    assert r.episodes[0].effective_churn_date < r.episodes[0].confirmation_date


def test_administrative_censoring_while_active():
    events = [_e("u", "2017-02-01", "2017-04-01", row=1)]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].status == "active_at_observation_end"


def test_incomplete_grace_at_observation_end():
    events = [_e("u", "2017-02-15", "2017-03-10", row=1)]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].status == "incomplete_grace_at_observation_end"
    assert r.episodes[0].effective_churn_date is None
    assert r.episodes[0].confirmation_date == date(2017, 4, 9)


def test_multiple_subscription_episodes():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-04-01", "2016-04-30", row=2),
        _e("u", "2016-07-01", "2016-07-31", row=3),
    ]
    r = reconstruct_customer(events, observation_end=OBS)
    assert len(r.episodes) == 3


def test_prefix_invariance_cutoff_before_later_cancel():
    events = [
        _e("u", "2016-01-01", "2016-03-01", row=1),
        _e("u", "2016-02-15", "2016-02-20", amount=0, cancel=1, row=2),
    ]
    full = reconstruct_customer(events, observation_end=OBS)
    cut = reconstruct_customer(
        events, observation_end=OBS, as_of=date(2016, 2, 1)
    )
    # Before cancel is known, expire remains March 1
    assert cut.episodes[0].last_expire_date == date(2016, 3, 1)
    assert full.episodes[0].last_expire_date == date(2016, 2, 20)
    # Observable historical state must not equal the retrospectively corrected expire
    assert cut.episodes[0].last_expire_date != full.episodes[0].last_expire_date


def test_prefix_invariance_cutoff_before_renewal_and_confirmation():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-03-15", "2016-04-14", row=2),
    ]
    early = reconstruct_customer(
        events, observation_end=OBS, as_of=date(2016, 2, 15)
    )
    assert early.episodes[0].status == "incomplete_grace_at_observation_end"
    assert early.episodes[0].effective_churn_date is None
    full = reconstruct_customer(events, observation_end=OBS)
    assert full.episodes[0].status == "confirmed_churn"
    # Retrospective label may change; early observable state was incomplete grace
    state = observable_state_at(early, as_of=date(2016, 2, 15))
    assert state == "in_grace"


def test_ordering_sensitivity_detects_divergence():
    # Construct a case where cancel-first vs renew-first yields different expire.
    events = [
        _e("u", "2016-01-01", "2016-02-15", amount=0, cancel=1, row=1),
        _e("u", "2016-01-01", "2016-03-01", amount=149, cancel=0, row=2),
    ]
    cmp = compare_ordering_sensitivity(events, observation_end=OBS)
    # Both should produce an episode; expire may differ by policy.
    p = cmp["primary"].episodes[0].last_expire_date
    a = cmp["alternative"].episodes[0].last_expire_date
    assert p == date(2016, 3, 1)
    # renew-before-cancel: renew sets expire to Mar1, then cancel sets to Feb15
    assert a == date(2016, 2, 15)
    assert cmp["changed"] is True


def test_reactivation_need_not_be_positive_payment():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-03-10", "2016-04-09", amount=0, cancel=0, row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].reactivation_date == date(2016, 3, 10)
    assert r.episodes[1].starts_with_payment_eligible is False
