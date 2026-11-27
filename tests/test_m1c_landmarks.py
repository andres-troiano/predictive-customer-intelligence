"""Synthetic tests for M1.C point-in-time landmark analytical datasets."""

from __future__ import annotations

from datetime import date, timedelta

from customer_intelligence.landmarks.construct import build_customer_landmark_records
from customer_intelligence.landmarks.features import FEATURE_CATALOG, extract_landmark_features
from customer_intelligence.landmarks.protocol import (
    TemporalPartition,
    assign_partition,
    frozen_protocol,
)
from customer_intelligence.lifecycle.reconstruct import (
    SameDayPolicy,
    SubscriptionEvent,
    reconstruct_customer,
    observable_state_at,
)


def _e(
    msno: str,
    txn: str,
    expire: str,
    *,
    amount: int = 149,
    cancel: int = 0,
    plan_days: int = 30,
    price: int | None = None,
    auto: int = 1,
    row: int = 1,
    payment: bool | None = None,
) -> SubscriptionEvent:
    exp = date.fromisoformat(expire)
    td = date.fromisoformat(txn)
    is_pay = (amount > 0 and cancel == 0) if payment is None else payment
    return SubscriptionEvent(
        msno=msno,
        transaction_date=td,
        membership_expire_date=exp,
        actual_amount_paid=amount,
        plan_list_price=price if price is not None else (amount if amount > 0 else 149),
        payment_plan_days=plan_days,
        is_auto_renew=auto,
        is_cancel=cancel,
        source_file="synthetic",
        representative_source_row_number=row,
        is_payment_eligible=is_pay,
        expire_before_transaction=exp < td,
    )


PROTO = frozen_protocol()
OBS = PROTO.observation_end


def test_one_record_per_customer_landmark():
    events = [
        _e("u", "2015-02-01", "2015-03-03", row=1),
        _e("u", "2015-03-03", "2015-04-02", row=2),
        _e("u", "2015-04-02", "2015-05-02", row=3),
    ]
    rows = build_customer_landmark_records(
        msno="u",
        acquisition_date=date(2015, 2, 1),
        events=events,
        registration_to_acquisition_days=0,
        proto=PROTO,
    )
    assert len(rows) == 2
    assert {(r["msno"], r["landmark_days"]) for r in rows} == {("u", 30), ("u", 60)}


def test_feature_availability_uses_prefix_only():
    """Future payments after landmark must not enter observed features."""
    acq = date(2015, 2, 1)
    events = [
        _e("u", "2015-02-01", "2015-03-03", amount=100, row=1),
        _e("u", "2015-03-03", "2015-04-02", amount=100, row=2),
        _e("u", "2015-05-01", "2015-05-31", amount=999, row=3),  # after L30
    ]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    assert l30["landmark_date"] == date(2015, 3, 3)
    assert l30["cum_observed_payment_amount_ntd"] == 200
    assert l30["n_observed_payments"] == 2
    assert 999 not in (
        l30["last_eligible_payment_amount_ntd"],
        l30["cum_observed_payment_amount_ntd"],
    )


def test_no_target_overlap_and_exact_monetary_reconciliation():
    acq = date(2015, 1, 1)
    events = [
        _e("u", "2015-01-01", "2015-01-31", amount=100, row=1),
        _e("u", "2015-01-31", "2015-03-02", amount=100, row=2),
        _e("u", "2015-03-02", "2015-04-01", amount=100, row=3),
        _e("u", "2015-04-01", "2015-05-01", amount=50, row=4),
    ]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    for r in rows:
        assert r["monetary_label_mature"] is True
        assert r["monetary_reconciliation_ok"] is True
        assert (
            r["observed_payments_ntd"] + r["remaining_payments_ntd"]
            == r["total_h180_payments_ntd"]
        )
        # Remaining is strictly after landmark.
        T = r["landmark_date"]
        rem_amt = sum(
            e.actual_amount_paid
            for e in events
            if e.is_payment_eligible
            and e.transaction_date > T
            and e.transaction_date <= acq + timedelta(days=180)
        )
        obs_amt = sum(
            e.actual_amount_paid
            for e in events
            if e.is_payment_eligible
            and acq <= e.transaction_date <= T
            and e.transaction_date <= acq + timedelta(days=180)
        )
        assert r["remaining_payments_ntd"] == rem_amt
        assert r["observed_payments_ntd"] == obs_amt


def test_incomplete_followup_targets_are_null_not_zero():
    # Acquisition so late that H180 exceeds observation end.
    acq = date(2016, 12, 1)
    events = [_e("u", "2016-12-01", "2016-12-31", amount=149, row=1)]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    for r in rows:
        assert r["monetary_label_mature"] is False
        assert r["remaining_payments_ntd"] is None
        assert r["total_h180_payments_ntd"] is None
        # Observed through landmark may still be known.
        assert r["observed_payments_ntd"] == 149


def test_churned_customer_retained_in_economic_population():
    acq = date(2015, 2, 1)
    # Short plan then confirmed churn before L60; later reactivation payment within H180.
    # expire 2015-02-15 → confirm 2015-03-17; L60=2015-04-02 is past confirmation.
    events = [
        _e("u", "2015-02-01", "2015-02-15", amount=149, row=1),
        # Reactivation after L60 so remaining-at-L60 is nonzero while state is churned/reactivating.
        _e("u", "2015-04-10", "2015-05-10", amount=149, row=2),
    ]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l60 = next(r for r in rows if r["landmark_days"] == 60)
    assert l60["population_c_member"] is True
    assert l60["monetary_label_mature"] is True
    assert l60["landmark_lifecycle_state"] == "confirmed_churned"
    assert l60["remaining_payments_ntd"] == 149
    assert l60["survival_risk_set_eligible"] is False
    # Economic population retains the customer at both landmarks.
    assert all(r["population_c_member"] and r["monetary_label_mature"] for r in rows)


def test_acquisition_anchored_survival_eligibility_and_grace_exclusion():
    acq = date(2015, 3, 1)
    events = [_e("u", "2015-03-01", "2015-03-20", amount=149, row=1)]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    # L30 = 2015-03-31; expire 2015-03-20 → in grace
    assert l30["landmark_lifecycle_state"] == "in_grace"
    assert l30["survival_risk_set_eligible"] is False


def test_expire_exactly_on_landmark_included_inclusive_active():
    acq = date(2015, 3, 1)
    # Expire exactly on L30 — inclusive-active risk set includes this customer.
    events = [_e("u", "2015-03-01", "2015-03-31", amount=149, plan_days=30, row=1)]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    assert l30["landmark_date"] == date(2015, 3, 31)
    assert l30["landmark_lifecycle_state"] == "active"
    assert l30["survival_risk_set_eligible"] is True
    assert l30["expire_equals_landmark"] is True
    assert l30["excluded_expire_exactly_on_landmark"] is False
    assert l30["structured_comparator_eligible"] is True
    # Effective churn on landmark ⇒ calendar residual duration 0.
    assert l30["effective_churn_event_indicator"] == 1
    assert l30["effective_event_date"] == date(2015, 3, 31)
    assert l30["observed_residual_duration_days"] == 0
    assert l30["zero_calendar_duration_event"] is True


def test_positive_survival_durations_and_confirmation():
    acq = date(2015, 1, 1)
    events = [
        _e("u", "2015-01-01", "2015-01-31", row=1),
        _e("u", "2015-01-31", "2015-03-02", row=2),
        # then churn at 2015-03-02; confirm 2015-04-01
    ]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    assert l30["survival_risk_set_eligible"] is True
    assert l30["effective_churn_event_indicator"] == 1
    assert l30["effective_event_date"] == date(2015, 3, 2)
    assert l30["confirmation_date"] == date(2015, 4, 1)
    assert l30["observed_residual_duration_days"] == (
        date(2015, 3, 2) - date(2015, 1, 31)
    ).days
    assert l30["observed_residual_duration_days"] > 0
    assert l30["confirmation_date"] > l30["effective_event_date"]


def test_ascertainment_event_confirmed_before_observation_cutoff():
    """E=2017-02-27, confirm=2017-03-29, C=2017-03-31 → ascertainable (grace once)."""
    C = date(2017, 3, 31)
    assert PROTO.observation_cutoff() == C
    assert PROTO.effective_event_cutoff() == date(2017, 3, 1)
    acq = date(2016, 10, 1)  # H150 end = 2017-02-28; L30 = 2016-10-31
    events = [
        _e("u", "2016-10-01", "2017-02-27", plan_days=150, amount=894, row=1),
    ]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    assert l30["survival_risk_set_eligible"] is True
    assert l30["effective_event_date"] == date(2017, 2, 27)
    assert l30["confirmation_date"] == date(2017, 3, 29)
    assert l30["confirmation_date"] <= C
    assert l30["effective_churn_event_indicator"] == 1
    assert l30["observation_cutoff_date"] == C
    assert l30["effective_event_cutoff_date"] == date(2017, 3, 1)
    assert l30["ascertainment_cutoff_date"] == C  # confirmation bound is C


def test_ascertainment_event_on_effective_event_cutoff():
    """E = C-30, confirmation exactly on C → ascertainable."""
    C = date(2017, 3, 31)
    E = date(2017, 3, 1)
    acq = date(2016, 10, 10)  # H150 = 2017-03-09; L30 = 2016-11-09
    events = [_e("u", "2016-10-10", "2017-03-01", plan_days=150, amount=894, row=1)]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    assert l30["effective_event_date"] == E
    assert l30["confirmation_date"] == C
    assert l30["effective_churn_event_indicator"] == 1
    assert PROTO.confirmation_ascertainable(C, observation_cutoff=C) is True


def test_ascertainment_insufficient_confirmation_followup():
    """E after C-30 ⇒ confirmation after C → not a confirmed event."""
    C = date(2017, 3, 31)
    acq = date(2016, 10, 20)  # H150 = 2017-03-19; L30 = 2016-11-19
    # E=2017-03-10 > 2017-03-01; conf=2017-04-09 > C
    events = [_e("u", "2016-10-20", "2017-03-10", plan_days=150, amount=894, row=1)]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    assert l30["survival_risk_set_eligible"] is True
    assert l30["unconfirmed_effective_churn_flag"] is True
    assert l30["effective_churn_event_indicator"] != 1
    assert l30["confirmation_date"] is None or l30["effective_churn_event_indicator"] == 0


def test_ascertainment_at_historical_fitting_cutoff():
    """At initial fit F=2015-11-01, confirmation must be <= F (not F-30)."""
    F = date(2015, 11, 1)
    assert PROTO.effective_event_cutoff(F) == date(2015, 10, 2)
    # acq 2015-04-30 → H150=2015-09-27; choose E with F-30 < conf <= F.
    acq = date(2015, 4, 30)
    events = [
        _e("u", "2015-04-30", "2015-06-15", row=1),
        _e("u", "2015-06-15", "2015-09-15", plan_days=90, amount=500, row=2),
    ]
    # E=2015-09-15, conf=2015-10-15: <= F, > F-30. Double-grace would reject.
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    assert l30["temporal_partition"] == "initial_train"
    assert l30["effective_churn_event_indicator"] == 1
    assert l30["confirmation_date"] == date(2015, 10, 15)
    assert l30["confirmation_date"] <= F
    assert l30["confirmation_date"] > PROTO.effective_event_cutoff(F)
    assert l30["survival_label_available_at_initial_fit"] is True
    assert l30["survival_label_available_at_selection"] is True


def test_unconfirmed_effective_churn_not_labeled_event():
    """Confirmation after observation cutoff C is not a confirmed event."""
    acq = date(2016, 10, 20)
    events = [
        _e("u", "2016-10-20", "2017-03-10", plan_days=150, amount=894, row=1),
    ]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    assert l30["survival_risk_set_eligible"] is True
    assert l30["unconfirmed_effective_churn_flag"] is True
    assert l30["effective_churn_event_indicator"] != 1


def test_prefix_invariance_when_future_transactions_appended():
    acq = date(2015, 2, 1)
    base = [
        _e("u", "2015-02-01", "2015-03-03", amount=100, row=1),
        _e("u", "2015-03-03", "2015-04-02", amount=100, row=2),
    ]
    future = base + [
        _e("u", "2015-06-01", "2015-07-01", amount=500, row=3),
    ]
    r0 = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=base, proto=PROTO
    )
    r1 = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=future, proto=PROTO
    )
    for a, b in zip(r0, r1):
        # Features and risk-set eligibility must match; remaining money may differ.
        for key in (
            "cum_observed_payment_amount_ntd",
            "n_observed_payments",
            "landmark_lifecycle_state",
            "survival_risk_set_eligible",
            "structured_comparator_eligible",
            "observable_plan_days",
            "remaining_entitlement_days",
            "prefix_n_same_day_multi_event_days",
        ):
            assert a[key] == b[key], key


def test_partition_assignment_no_overlap_windows():
    proto = PROTO
    assert (
        assign_partition(date(2015, 2, 15), proto) == TemporalPartition.INITIAL_TRAIN
    )
    assert assign_partition(date(2015, 11, 15), proto) == TemporalPartition.VALIDATION
    assert assign_partition(date(2016, 8, 1), proto) == TemporalPartition.HELD_OUT
    assert assign_partition(date(2015, 6, 1), proto) == TemporalPartition.OUTSIDE_PRIMARY
    # Windows disjoint by construction
    train = {d for d in (date(2015, 1, 1), date(2015, 4, 30))}
    valid = {d for d in (date(2015, 11, 1), date(2015, 12, 31))}
    held = {d for d in (date(2016, 7, 1), date(2016, 9, 30))}
    assert train.isdisjoint(valid) and valid.isdisjoint(held) and train.isdisjoint(held)


def test_label_availability_flags_respect_fit_cutoffs():
    # Train acquisition: labels mature before initial fit.
    rows = build_customer_landmark_records(
        msno="u",
        acquisition_date=date(2015, 4, 30),
        events=[_e("u", "2015-04-30", "2015-05-30", row=1)],
        proto=PROTO,
    )
    assert all(r["monetary_label_available_at_initial_fit"] for r in rows)
    assert all(r["temporal_partition"] == "initial_train" for r in rows)

    # Held-out acquisition: monetary mature by obs end but not at initial fit.
    rows_h = build_customer_landmark_records(
        msno="v",
        acquisition_date=date(2016, 7, 1),
        events=[_e("v", "2016-07-01", "2016-07-31", row=1)],
        proto=PROTO,
    )
    assert all(r["temporal_partition"] == "held_out" for r in rows_h)
    assert all(r["monetary_label_available_at_initial_fit"] is False for r in rows_h)
    assert all(r["monetary_label_mature"] is True for r in rows_h)


def test_identical_monetary_maturity_across_landmarks_same_customer():
    rows = build_customer_landmark_records(
        msno="u",
        acquisition_date=date(2015, 3, 1),
        events=[
            _e("u", "2015-03-01", "2015-03-31", row=1),
            _e("u", "2015-03-31", "2015-04-30", row=2),
        ],
        proto=PROTO,
    )
    assert rows[0]["monetary_label_mature"] == rows[1]["monetary_label_mature"]
    assert rows[0]["total_h180_payments_ntd"] == rows[1]["total_h180_payments_ntd"]


def test_structured_comparator_point_in_time_monthly_plan():
    acq = date(2015, 2, 1)
    events = [
        _e("u", "2015-02-01", "2015-03-03", plan_days=30, amount=149, row=1),
        _e("u", "2015-03-03", "2015-04-02", plan_days=30, amount=149, row=2),
    ]
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    assert l30["survival_risk_set_eligible"] is True
    assert l30["observable_plan_days"] == 30
    assert l30["structured_comparator_eligible"] is True

    # 90-day plan: survival eligible possible, structured false.
    events90 = [_e("u", "2015-02-01", "2015-05-02", plan_days=90, amount=447, row=1)]
    rows90 = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events90, proto=PROTO
    )
    l30b = next(r for r in rows90 if r["landmark_days"] == 30)
    assert l30b["survival_risk_set_eligible"] is True
    assert l30b["structured_comparator_eligible"] is False


def test_ambiguous_same_day_plan_not_inferred():
    acq = date(2015, 2, 1)
    events = [
        _e("u", "2015-02-01", "2015-03-03", plan_days=30, amount=149, row=1),
        _e("u", "2015-03-03", "2015-04-02", plan_days=30, amount=149, row=2),
        _e("u", "2015-03-03", "2015-06-01", plan_days=90, amount=447, row=3),
    ]
    rows = build_customer_landmark_records(
        msno="u",
        acquisition_date=acq,
        events=events,
        proto=PROTO,
        same_day_policy=SameDayPolicy.CANCEL_BEFORE_RENEW,
    )
    l30 = next(r for r in rows if r["landmark_days"] == 30)
    assert l30["observable_plan_ambiguous"] is True
    assert l30["observable_plan_days"] is None
    assert l30["structured_comparator_eligible"] is False


def test_m1a_m1b_contract_helpers_still_hold_on_fixture():
    """Regression: payment eligibility and acquisition-anchored state semantics."""
    acq = date(2015, 1, 15)
    # Pre-acq free trial that confirms before paid acquisition (new episode).
    events = [
        _e("u", "2014-11-01", "2014-11-15", amount=0, payment=False, row=1),
        # confirm 2014-12-15; paid acquisition starts a later episode
        _e("u", "2015-01-15", "2015-02-14", amount=149, row=2),
        _e("u", "2015-02-14", "2015-03-16", amount=149, row=3),
    ]
    full = reconstruct_customer(
        events, observation_end=OBS, acquisition_date=acq, store_intervals=False
    )
    assert full.customer.had_pre_acquisition_entitlement is True
    assert full.customer.acquisition_is_historical_episode_1 is False
    cut = reconstruct_customer(
        events,
        observation_end=OBS,
        acquisition_date=acq,
        as_of=acq + timedelta(days=30),
        store_intervals=False,
    )
    state = observable_state_at(
        cut, as_of=acq + timedelta(days=30), acquisition_date=acq
    )
    assert state == "active"
    rows = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=events, proto=PROTO
    )
    assert all(r["population_c_member"] for r in rows)
    assert all(r["had_pre_acquisition_entitlement"] for r in rows)


def test_feature_catalog_covers_exported_features():
    required = {
        "registration_to_acquisition_days",
        "cum_observed_payment_amount_ntd",
        "n_observed_payments",
        "observable_plan_days",
        "landmark_lifecycle_state",
        "remaining_entitlement_days",
        "prefix_acquisition_anchor_unresolved",
    }
    assert required.issubset(FEATURE_CATALOG.keys())


def test_risk_set_eligibility_independent_of_future_outcomes():
    """Appending post-landmark churn must not change L30 risk-set eligibility."""
    acq = date(2015, 2, 1)
    base = [
        _e("u", "2015-02-01", "2015-04-01", plan_days=60, amount=298, row=1),
    ]
    with_future_churn = base  # already will churn later; add explicit later non-renewal
    # Add a far-future reactivation after confirmation that shouldn't affect L30 eligibility.
    with_future = base + [
        _e("u", "2015-06-01", "2015-07-01", amount=149, row=2),
    ]
    r0 = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=base, proto=PROTO
    )
    r1 = build_customer_landmark_records(
        msno="u", acquisition_date=acq, events=with_future, proto=PROTO
    )
    assert r0[0]["survival_risk_set_eligible"] == r1[0]["survival_risk_set_eligible"]
    assert r0[0]["survival_risk_set_eligible"] is True
