"""Unit tests for M4.A monetary / renewal diagnostic helpers."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from customer_intelligence.m4a.config import load_m4a_config
from customer_intelligence.m4a.stats import (
    classify_payment_vs_expire,
    concentration_shares,
    constant_price_errors,
    hypothetical_renewal_grid,
    remaining_payment_events,
    split_remaining_payments,
    summarize_continuous,
    three_component_variance_decomposition,
    variance_decomposition_by_count,
    zero_positive_split,
)


def test_landmark_day_payment_excluded_from_remaining():
    a = date(2015, 1, 1)
    t = a + timedelta(days=30)
    pays = [(a, 100), (t, 50), (t + timedelta(days=1), 75)]
    rem = remaining_payment_events(pays, acquisition_date=a, landmark_date=t)
    assert rem == [(t + timedelta(days=1), 75)]
    split = split_remaining_payments(pays, acquisition_date=a, landmark_date=t)
    assert split.remaining == 75
    assert split.y_early == 75
    assert split.y_tail == 0


def test_payment_exact_age_150_is_early_and_180_is_tail():
    a = date(2015, 1, 1)
    t = a + timedelta(days=30)
    p150 = a + timedelta(days=150)
    p180 = a + timedelta(days=180)
    p181 = a + timedelta(days=181)
    pays = [(p150, 10), (p180, 20), (p181, 999)]
    split = split_remaining_payments(pays, acquisition_date=a, landmark_date=t)
    assert split.y_early == 10
    assert split.y_tail == 20
    assert split.remaining == 30
    assert split.reconciles
    rem = remaining_payment_events(pays, acquisition_date=a, landmark_date=t)
    assert rem == [(p150, 10), (p180, 20)]


def test_multiple_same_day_payments_preserved():
    a = date(2015, 1, 1)
    t = a + timedelta(days=30)
    d = t + timedelta(days=10)
    pays = [(d, 40), (d, 60)]
    rem = remaining_payment_events(pays, acquisition_date=a, landmark_date=t)
    assert len(rem) == 2
    assert sum(x[1] for x in rem) == 100


def test_zero_payment_customers_retained_in_summaries():
    y = np.array([0.0, 0.0, 100.0])
    zp = zero_positive_split(y)
    assert zp["n"] == 3
    assert zp["n_zero"] == 2
    assert zp["frac_zero"] == pytest.approx(2 / 3)
    s = summarize_continuous(y, percentiles=[50])
    assert s["n"] == 3
    assert s["mean"] == pytest.approx(100 / 3)


def test_cancellations_and_ineligible_not_in_payment_tuples():
    # Helper operates on already-eligible payment tuples; document contract.
    a = date(2015, 1, 1)
    t = a + timedelta(days=30)
    eligible_only = [(t + timedelta(days=5), 149)]
    rem = remaining_payment_events(eligible_only, acquisition_date=a, landmark_date=t)
    assert rem == eligible_only


def test_immature_semantics_not_coerced_in_helpers():
    # split helpers assume mature windows; immature -> null is enforced upstream.
    y = np.array([0.0, 10.0])
    assert zero_positive_split(y)["n_zero"] == 1


def test_horizon_identity_and_variance_decomposition():
    a = date(2015, 1, 1)
    t = a + timedelta(days=60)
    pays = [
        (a + timedelta(days=90), 100),
        (a + timedelta(days=160), 50),
    ]
    split = split_remaining_payments(pays, acquisition_date=a, landmark_date=t)
    assert split.y_early + split.y_tail == split.remaining

    y = np.array([0.0, 100.0, 100.0, 200.0])
    n = np.array([0, 1, 1, 2])
    vd = variance_decomposition_by_count(y, n)
    assert vd["reconciles"]
    assert vd["var_between"] + vd["var_within"] == pytest.approx(vd["var_y"])


def test_hypothetical_schedule_boundaries_and_e0_equals_t():
    a = date(2015, 1, 1)
    t = a + timedelta(days=30)
    # E0 == T
    grid = hypothetical_renewal_grid(
        landmark_date=t,
        expire_at_landmark=t,
        acquisition_date=a,
        horizon_days=180,
        plan_days=30,
    )
    assert t not in grid  # strictly after T
    assert all(d > t for d in grid)
    assert all(d <= a + timedelta(days=180) for d in grid)
    # first opportunity is T+30
    assert grid[0] == t + timedelta(days=30)


def test_classify_payment_vs_expire():
    e0 = date(2015, 2, 1)
    assert classify_payment_vs_expire(date(2015, 1, 31), e0) == "before"
    assert classify_payment_vs_expire(e0, e0) == "exact"
    assert classify_payment_vs_expire(date(2015, 2, 2), e0) == "after"


def test_concentration_tie_rule_deterministic():
    y = np.array([10.0, 10.0, 5.0, 1.0])
    ids = ["b", "a", "c", "d"]
    c1 = concentration_shares(y, fractions=[0.25], ids=ids)
    c2 = concentration_shares(y, fractions=[0.25], ids=ids)
    assert c1 == c2
    # k = round(4*0.25)=1; after sort Y desc then id asc among ties: id 'a' before 'b'
    assert c1["by_fraction"]["0.25"]["k"] == 1


def test_config_excludes_held_out_and_outside_primary():
    cfg = load_m4a_config()
    assert cfg.development_partitions == ("initial_train", "validation")
    assert "held_out" in cfg.excluded_partitions
    assert "outside_primary" in cfg.excluded_partitions
    assert cfg.held_out_partition == "held_out"
    assert cfg.landmarks_days == [30, 60]
    assert cfg.horizon_days == 180
    assert cfg.survival_horizon_days == 150


def test_three_component_variance_isolates_zero_mass():
    # Zeros plus within-count noise among positive N
    y = np.array([0.0, 0.0, 100.0, 140.0, 200.0, 260.0])
    n = np.array([0, 0, 1, 1, 2, 2])
    full = variance_decomposition_by_count(y, n)
    three = three_component_variance_decomposition(y, n)
    assert three["reconciles"]
    assert three["n_positive_payment_customers"] == 4
    assert three["q_any_payment"] == pytest.approx(4 / 6)
    assert three["component_A_any_payment"] > 0
    # Positive-only between share is below 1 due to within-count noise
    assert three["positive_only_between_share"] < 1.0
    # Including N=0 increases the overall between-count share vs positive-only
    assert full["frac_between"] > three["positive_only_between_share"]
    assert three["frac_A"] + three["frac_B"] + three["frac_C"] == pytest.approx(1.0)


def test_constant_price_exact_and_error():
    y = np.array([0.0, 100.0, 250.0])
    n = np.array([0, 1, 2])
    p = np.array([100.0, 100.0, 100.0])
    res = constant_price_errors(y, n, p)
    assert res["n_eligible"] == 3
    assert res["frac_exact_match"] == pytest.approx(2 / 3)
    # third: hat=200, y=250, signed error = -50; mae = (0+0+50)/3
    assert res["mae"] == pytest.approx(50 / 3)
    assert res["mean_signed_error"] == pytest.approx(-50 / 3)


def test_constant_price_skips_null_prices():
    y = np.array([100.0, 200.0])
    n = np.array([1, 2])
    p = np.array([np.nan, 100.0])
    res = constant_price_errors(y, n, p)
    assert res["n_eligible"] == 1
    assert res["n_missing_price"] == 1
    assert res["frac_exact_match"] == pytest.approx(1.0)


def test_mae_includes_exact_match_zeros_identity():
    """Document denominator: overall MAE = (1-p_exact)*MAE_nonmatch when matches are exact."""
    abs_diffs = np.array([0.0, 0.0, 0.0, 300.0])  # 75% exact
    overall = float(np.mean(abs_diffs))
    non = abs_diffs[abs_diffs > 0]
    assert overall == pytest.approx(75.0)
    assert float(np.mean(non)) == pytest.approx(300.0)
    assert overall / (len(non) / len(abs_diffs)) == pytest.approx(300.0)


def test_e0_equals_t_grid_excludes_landmark_day():
    a = date(2015, 1, 1)
    t = a + timedelta(days=30)
    grid = hypothetical_renewal_grid(
        landmark_date=t,
        expire_at_landmark=t,
        acquisition_date=a,
        horizon_days=180,
        plan_days=30,
    )
    assert t not in grid
    assert grid[0] == t + timedelta(days=30)
