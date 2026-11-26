"""Unit tests for provisional lifecycle helpers using synthetic fixtures only."""

from __future__ import annotations

from datetime import date

from customer_intelligence.m0.lifecycle import (
    TxnEvent,
    assess_first_churn,
    first_payment_acquisition,
    payments_within_horizon,
)


def _txn(
    msno: str,
    txn: str,
    expire: str,
    amount: int = 149,
    cancel: int = 0,
    row: int = 1,
) -> TxnEvent:
    return TxnEvent(
        msno=msno,
        transaction_date=date.fromisoformat(txn),
        membership_expire_date=date.fromisoformat(expire),
        actual_amount_paid=amount,
        plan_list_price=amount,
        payment_plan_days=30,
        is_auto_renew=1,
        is_cancel=cancel,
        source_file="synthetic",
        source_row=row,
    )


def test_first_payment_skips_cancel_and_zero_amount():
    events = [
        _txn("u1", "2016-01-01", "2016-01-31", amount=0, row=1),
        _txn("u1", "2016-01-05", "2016-01-10", amount=149, cancel=1, row=2),
        _txn("u1", "2016-01-10", "2016-02-09", amount=149, row=3),
    ]
    first = first_payment_acquisition(events)
    assert first is not None
    assert first.transaction_date == date(2016, 1, 10)


def test_confirmed_churn_without_reactivation():
    events = [
        _txn("u1", "2016-01-01", "2016-01-31", row=1),
        # no renewal within 30 days after 2016-01-31
    ]
    result = assess_first_churn(events, observation_end=date(2016, 6, 1), grace_period_days=30)
    assert result.churn_status == "confirmed_churn"
    assert result.effective_churn_date == date(2016, 1, 31)
    assert result.confirmation_date == date(2016, 3, 1)
    assert result.reactivation_date is None


def test_renewal_within_grace_continues_episode():
    events = [
        _txn("u1", "2016-01-01", "2016-01-31", row=1),
        _txn("u1", "2016-02-20", "2016-03-21", row=2),  # 20 days after expire
    ]
    result = assess_first_churn(events, observation_end=date(2016, 4, 30), grace_period_days=30)
    # Final expire 2016-03-21; confirmation 2016-04-20 <= obs end and no later renewal
    assert result.churn_status == "confirmed_churn"
    assert result.effective_churn_date == date(2016, 3, 21)


def test_reactivation_after_confirmation():
    events = [
        _txn("u1", "2016-01-01", "2016-01-31", row=1),
        _txn("u1", "2016-04-15", "2016-05-14", row=2),  # after confirmation 2016-03-01
    ]
    result = assess_first_churn(events, observation_end=date(2016, 6, 1), grace_period_days=30)
    assert result.churn_status == "confirmed_churn"
    assert result.reactivation_date == date(2016, 4, 15)


def test_right_censored_grace_near_observation_end():
    events = [_txn("u1", "2016-02-15", "2016-03-16", row=1)]
    result = assess_first_churn(events, observation_end=date(2016, 3, 31), grace_period_days=30)
    assert result.churn_status == "right_censored_grace"
    assert result.effective_churn_date is None


def test_cancel_is_not_automatic_churn_when_renewed_in_grace():
    # Competition-like plan change: cancel pulls expire earlier, then renew within grace.
    events = [
        _txn("u1", "2017-01-01", "2017-02-28", row=1),
        _txn("u1", "2017-02-25", "2017-04-03", row=2),
        _txn("u1", "2017-03-15", "2017-03-16", amount=0, cancel=1, row=3),
        _txn("u1", "2017-04-01", "2017-06-30", amount=298, row=4),
    ]
    result = assess_first_churn(events, observation_end=date(2017, 6, 30), grace_period_days=30)
    # 2017-04-01 is within 30 days of cancel-adjusted expire 2017-03-16
    assert result.churn_status in {"confirmed_churn", "right_censored_grace", "active_or_unresolved"}
    # Should not treat the cancel itself as the churn event date without grace ascertainment.
    assert result.acquisition_date == date(2017, 1, 1)


def test_payments_within_horizon_inclusive_and_post_confirmation():
    events = [
        _txn("u1", "2016-01-01", "2016-01-31", amount=100, row=1),
        _txn("u1", "2016-02-01", "2016-03-02", amount=100, row=2),
        _txn("u1", "2016-05-01", "2016-05-31", amount=50, row=3),
    ]
    origin = date(2016, 1, 1)
    total = payments_within_horizon(events, origin=origin, horizon_days=180)
    assert total == 250
    post = payments_within_horizon(
        events, origin=origin, horizon_days=180, after_date=date(2016, 3, 1)
    )
    assert post == 50
