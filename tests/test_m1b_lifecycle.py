"""Synthetic tests for M1.B lifecycle reconstruction (including targeted review)."""

from __future__ import annotations

from datetime import date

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
        _e("u", "2016-01-20", "2016-02-28", row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS)
    assert len(r.episodes) == 1
    assert r.episodes[0].last_expire_date == date(2016, 2, 28)


def test_renewal_during_grace_continues_episode():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-02-20", "2016-03-21", row=2),
    ]
    r = reconstruct_customer(events, observation_end=date(2016, 6, 1))
    assert len(r.episodes) == 1
    assert r.episodes[0].effective_churn_date == date(2016, 3, 21)


def test_renewal_exactly_at_grace_boundary_continues():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-03-01", "2016-03-31", row=2),
    ]
    r = reconstruct_customer(events, observation_end=date(2016, 6, 1))
    assert len(r.episodes) == 1
    assert r.episodes[0].last_expire_date == date(2016, 3, 31)


def test_renewal_after_grace_starts_new_episode():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-03-02", "2016-04-01", row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 1, 1))
    assert len(r.episodes) == 2
    assert r.episodes[0].status == "confirmed_churn"
    assert r.episodes[0].reactivation_date == date(2016, 3, 2)


def test_cancellation_shortens_entitlement():
    events = [
        _e("u", "2016-01-01", "2016-03-01", row=1),
        _e("u", "2016-01-15", "2016-01-20", amount=0, cancel=1, row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].last_expire_date == date(2016, 1, 20)


def test_same_day_cancel_and_renew_primary_policy():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-01-31", "2016-01-31", amount=0, cancel=1, row=2),
        _e("u", "2016-01-31", "2016-03-01", amount=149, cancel=0, row=3),
    ]
    r = reconstruct_customer(
        events, observation_end=OBS, same_day_policy=SameDayPolicy.CANCEL_BEFORE_RENEW
    )
    assert r.episodes[0].last_expire_date == date(2016, 3, 1)


def test_valid_zero_payment_renewal_extends_entitlement():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-01-31", "2016-03-01", amount=0, cancel=0, row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].last_expire_date == date(2016, 3, 1)


def test_multiple_distinct_same_day_payments_kept_in_one_episode():
    events = [
        _e("u", "2016-01-01", "2016-01-31", amount=149, plan_days=30, row=1),
        _e("u", "2016-01-01", "2016-07-01", amount=799, plan_days=180, row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 1, 1))
    assert r.episodes[0].last_expire_date == date(2016, 7, 1)


def test_prepaid_long_duration_plan():
    events = [_e("u", "2016-01-01", "2017-06-01", amount=1788, plan_days=365, row=1)]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].status == "active_at_observation_end"


def test_invalid_expiration_does_not_fabricate_entitlement():
    events = [
        _e("u", "2016-01-01", "2015-12-01", row=1, expire_before=True),
        _e("u", "2016-02-01", "2016-03-01", row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 2, 1))
    assert r.episodes[0].episode_start_date == date(2016, 2, 1)


def test_pre_acquisition_free_episode_then_paid_acquisition():
    events = [
        _e("u", "2015-12-01", "2015-12-31", amount=0, row=1),
        _e("u", "2016-01-10", "2016-02-09", row=2),
    ]
    r = reconstruct_customer(
        events, observation_end=OBS, acquisition_date=date(2016, 1, 10)
    )
    assert r.customer.had_pre_acquisition_entitlement is True
    assert r.customer.acquisition_episode_id == 1
    assert r.customer.acquisition_is_historical_episode_1 is True


def test_acquisition_in_historical_episode_other_than_1():
    events = [
        _e("u", "2015-06-01", "2015-06-30", amount=0, row=1),
        # Confirmed historical churn, then paid acquisition starts episode 2.
        _e("u", "2016-01-10", "2016-02-09", amount=149, row=2),
    ]
    r = reconstruct_customer(
        events, observation_end=OBS, acquisition_date=date(2016, 1, 10)
    )
    assert r.customer.acquisition_episode_id == 2
    assert r.customer.acquisition_is_historical_episode_1 is False
    assert r.customer.had_pre_acquisition_entitlement is True
    cut = reconstruct_customer(
        events,
        observation_end=OBS,
        acquisition_date=date(2016, 1, 10),
        as_of=date(2016, 2, 9),
    )
    state = observable_state_at(
        cut, as_of=date(2016, 2, 9), acquisition_date=date(2016, 1, 10)
    )
    assert state == "active"


def test_l30_cannot_show_post_acquisition_reactivation_under_30d_grace():
    # Historical churn/reactivation exists, but post-acquisition reactivation
    # within L30 is impossible under inclusive 30-day grace after paid origin.
    events = [
        _e("u", "2015-01-01", "2015-01-31", amount=0, row=1),
        _e("u", "2015-04-01", "2015-04-30", amount=0, row=2),
        _e("u", "2016-01-01", "2016-01-31", amount=149, row=3),
    ]
    r = reconstruct_customer(
        events,
        observation_end=OBS,
        acquisition_date=date(2016, 1, 1),
        landmark_offsets=[30],
    )
    assert r.landmark_states[30] == "active"
    assert r.customer.first_reactivation_date is None or (
        r.customer.first_reactivation_date > date(2016, 1, 31)
    )


def test_reactivation_measured_relative_to_acquisition_episode():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-03-15", "2016-04-14", row=2),
    ]
    r = reconstruct_customer(
        events, observation_end=OBS, acquisition_date=date(2016, 1, 1)
    )
    assert r.customer.first_effective_churn_date == date(2016, 1, 31)
    assert r.customer.first_confirmation_date == date(2016, 3, 1)
    assert r.customer.first_reactivation_date == date(2016, 3, 15)


def test_cancel_only_after_confirmed_churn_does_not_reactivate():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-03-15", "2016-03-20", amount=0, cancel=1, row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 1, 1))
    assert len(r.episodes) == 1
    assert r.episodes[0].status == "confirmed_churn"
    assert r.episodes[0].reactivation_date is None
    assert r.customer.n_orphan_cancel_events == 1


def test_cancel_only_cannot_start_initial_episode():
    events = [_e("u", "2016-01-01", "2016-01-31", amount=0, cancel=1, row=1)]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 1, 1))
    assert r.episodes == [] or all(
        ep.status.startswith("unresolved") for ep in r.episodes
    )
    assert r.customer.n_orphan_cancel_events == 1
    assert r.customer.acquisition_anchor_unresolved is True


def test_cancellation_during_grace_shortens_and_can_confirm_earlier():
    events = [
        _e("u", "2016-01-01", "2016-02-28", row=1),
        _e("u", "2016-02-10", "2016-02-12", amount=0, cancel=1, row=2),
    ]
    r = reconstruct_customer(events, observation_end=date(2016, 6, 1))
    assert r.episodes[0].last_expire_date == date(2016, 2, 12)
    assert r.episodes[0].effective_churn_date == date(2016, 2, 12)
    assert r.episodes[0].confirmation_date == date(2016, 3, 13)


def test_valid_zero_payment_reactivation():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-03-10", "2016-04-09", amount=0, cancel=0, row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 1, 1))
    assert r.episodes[0].reactivation_date == date(2016, 3, 10)
    assert r.episodes[1].starts_with_payment_eligible is False


def test_expire_equals_transaction_date_is_same_day_entitlement():
    events = [_e("u", "2016-01-01", "2016-01-01", row=1)]
    r = reconstruct_customer(events, observation_end=OBS, acquisition_date=date(2016, 1, 1))
    assert len(r.episodes) == 1
    assert r.episodes[0].last_expire_date == date(2016, 1, 1)
    assert r.customer.acquisition_entitlement_established is True


def test_shorter_noncancel_expire_does_not_shorten():
    events = [
        _e("u", "2016-01-01", "2016-03-01", row=1),
        _e("u", "2016-01-15", "2016-02-01", row=2),
    ]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].last_expire_date == date(2016, 3, 1)


def test_churn_effective_precedes_confirmation():
    events = [_e("u", "2016-01-01", "2016-01-31", row=1)]
    r = reconstruct_customer(events, observation_end=date(2016, 6, 1))
    assert r.episodes[0].effective_churn_date < r.episodes[0].confirmation_date


def test_administrative_censoring_while_active():
    events = [_e("u", "2017-02-01", "2017-04-01", row=1)]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].status == "active_at_observation_end"


def test_incomplete_grace_at_observation_end():
    events = [_e("u", "2017-02-15", "2017-03-10", row=1)]
    r = reconstruct_customer(events, observation_end=OBS)
    assert r.episodes[0].status == "incomplete_grace_at_observation_end"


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
    cut = reconstruct_customer(events, observation_end=OBS, as_of=date(2016, 2, 1))
    assert cut.episodes[0].last_expire_date == date(2016, 3, 1)
    assert full.episodes[0].last_expire_date == date(2016, 2, 20)


def test_prefix_invariance_cutoff_before_renewal_and_confirmation():
    events = [
        _e("u", "2016-01-01", "2016-01-31", row=1),
        _e("u", "2016-03-15", "2016-04-14", row=2),
    ]
    early = reconstruct_customer(
        events, observation_end=OBS, as_of=date(2016, 2, 15), acquisition_date=date(2016, 1, 1)
    )
    assert early.episodes[0].status == "incomplete_grace_at_observation_end"
    state = observable_state_at(
        early, as_of=date(2016, 2, 15), acquisition_date=date(2016, 1, 1)
    )
    assert state == "in_grace"


def test_acquisition_without_reliable_entitlement_flagged():
    # Payment-eligible amount but invalid expire => cannot establish entitlement.
    events = [
        _e("u", "2016-01-01", "2015-12-01", amount=149, row=1, expire_before=True),
    ]
    r = reconstruct_customer(
        events, observation_end=OBS, acquisition_date=date(2016, 1, 1)
    )
    assert r.customer.acquisition_anchor_unresolved is True
    assert r.customer.acquisition_entitlement_established is False


def test_incomplete_h180_followup_still_reconstructs_but_diagnostics_separate():
    # Acquisition late: H180 not mature by obs end; reconstruction still runs.
    events = [_e("u", "2017-01-01", "2017-01-31", row=1)]
    r = reconstruct_customer(
        events, observation_end=OBS, acquisition_date=date(2017, 1, 1)
    )
    assert r.customer.acquisition_date == date(2017, 1, 1)
    assert date(2017, 1, 1).toordinal() + 180 > OBS.toordinal()


def test_ordering_sensitivity_detects_divergence():
    events = [
        _e("u", "2016-01-01", "2016-02-15", amount=0, cancel=1, row=1),
        _e("u", "2016-01-01", "2016-03-01", amount=149, cancel=0, row=2),
    ]
    cmp = compare_ordering_sensitivity(
        events, observation_end=OBS, acquisition_date=date(2016, 1, 1)
    )
    assert cmp["changed"] is True
    assert cmp["primary"].episodes[0].last_expire_date == date(2016, 3, 1)
    assert cmp["alternative"].episodes[0].last_expire_date == date(2016, 2, 15)
