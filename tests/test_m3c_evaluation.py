"""Focused tests for M3.C evaluation and interpretation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from customer_intelligence.m3c.bootstrap import (
    customer_mean_squared_error,
    paired_bootstrap_improvements,
    verify_mdb_equivalence,
)
from customer_intelligence.m3c.calibration import (
    calibration_in_the_large,
    equal_frequency_groups,
    expected_calibration_error,
    reliability_table,
    wilson_interval,
)
from customer_intelligence.m3c.data import assert_held_out_excluded
from customer_intelligence.m3c.risk import (
    capture_lift_at_fractions,
    random_targeting_reference,
)
from customer_intelligence.m3b.survival import event_probabilities, hazards_to_survival


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(50, 100)
    assert 0 <= lo <= 0.5 <= hi <= 1
    lo0, hi0 = wilson_interval(0, 20)
    assert lo0 == 0.0
    assert hi0 > 0


def test_calibration_gap_sign_and_units():
    pred = np.array([0.9, 0.8, 0.7])
    y = np.array([1.0, 1.0, 0.0])
    cil = calibration_in_the_large(pred, y)
    # mean pred 0.8, obs 2/3 ≈ 0.666 -> positive gap (overpredict survival)
    assert cil["signed_gap"] == pytest.approx(0.8 - 2 / 3)
    assert cil["signed_gap_pp"] == pytest.approx(cil["signed_gap"] * 100)
    assert cil["expected_churn_count"] == pytest.approx(0.6)
    assert cil["observed_churn_count"] == pytest.approx(1.0)


def test_equal_frequency_preserves_ties():
    pred = np.array([0.1, 0.1, 0.1, 0.5, 0.5, 0.9, 0.9, 0.9, 0.9])
    groups = equal_frequency_groups(pred, n_bins=3)
    # Tied 0.1 block must stay together
    flat = [set(g.tolist()) for g in groups]
    idxs_01 = set(np.where(pred == 0.1)[0].tolist())
    assert any(idxs_01.issubset(g) for g in flat)


def test_ece_manual():
    # Two equal groups with gaps 0.1 and 0.3
    rows = [
        {"n": 50, "signed_gap": 0.1},
        {"n": 50, "signed_gap": -0.3},
    ]
    ece = expected_calibration_error(rows)
    assert ece["ece"] == pytest.approx(0.2)
    assert ece["max_abs_gap"] == pytest.approx(0.3)


def test_reliability_table_and_ece_integration():
    rng = np.random.default_rng(0)
    pred = np.clip(rng.normal(0.7, 0.1, 200), 0.05, 0.95)
    y = (rng.random(200) < pred).astype(float)
    rows = reliability_table(pred, y, n_bins=5)
    assert 1 <= len(rows) <= 5
    assert sum(r["n"] for r in rows) == 200
    ece = expected_calibration_error(rows)
    assert ece["ece"] >= 0


def test_capture_lift_and_random_reference():
    # Perfect ranking: highest risk = all churners first
    risk = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01])
    churn = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    rows = capture_lift_at_fractions(risk, churn, [0.3])
    assert rows[0]["capture"] == pytest.approx(1.0)
    assert rows[0]["lift"] == pytest.approx(1.0 / 0.3)
    ref = random_targeting_reference([0.2, 0.3])
    assert ref[0]["capture"] == 0.2
    assert ref[0]["lift"] == 1.0


def test_capture_fractional_ties():
    # Four customers, two tied at top; budget 25% => take half of the tied pair
    risk = np.array([0.8, 0.8, 0.1, 0.05])
    churn = np.array([1.0, 0.0, 0.0, 0.0])
    rows = capture_lift_at_fractions(risk, churn, [0.25])
    # take 1 of 2 tied => expected 0.5 events of 1 total => capture 0.5
    assert rows[0]["n_targeted"] == pytest.approx(1.0)
    assert rows[0]["capture"] == pytest.approx(0.5)


def test_event_probability_mass_consistency():
    h = np.array([[0.2, 0.1, 0.05]])
    s = hazards_to_survival(h)
    p = event_probabilities(h, s)
    assert p.sum() + s[0, -1] == pytest.approx(1.0)


def test_mdb_customer_average_equivalence():
    S = np.array([[0.9, 0.8], [0.7, 0.5], [0.6, 0.4]])
    Y = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    assert verify_mdb_equivalence(S, Y)
    losses = customer_mean_squared_error(S, Y)
    assert losses.shape == (3,)


def test_paired_bootstrap_reproducible():
    rng = np.random.default_rng(1)
    n = 100
    loss_km = rng.random(n)
    loss_full = loss_km - 0.02 + rng.normal(0, 0.01, n)
    a = paired_bootstrap_improvements(
        {"full": loss_full, "km": loss_km},
        n_boot=200,
        seed=42,
        pairs=[("full", "km")],
    )
    b = paired_bootstrap_improvements(
        {"full": loss_full, "km": loss_km},
        n_boot=200,
        seed=42,
        pairs=[("full", "km")],
    )
    assert a["pairs"]["full_over_km"]["improvement_point"] == b["pairs"]["full_over_km"]["improvement_point"]
    assert a["pairs"]["full_over_km"]["ci95_low"] == b["pairs"]["full_over_km"]["ci95_low"]
    assert a["pairs"]["full_over_km"]["improvement_point"] > 0


def test_held_out_exclusion():
    df = pd.DataFrame({"temporal_partition": ["validation", "validation"]})
    assert_held_out_excluded(df)
    bad = pd.DataFrame({"temporal_partition": ["validation", "held_out"]})
    with pytest.raises(AssertionError):
        assert_held_out_excluded(bad)


def test_subgroup_unknown_and_structured_labels():
    from customer_intelligence.m3c.subgroups import assign_subgroup_labels
    from customer_intelligence.m3c.data import LandmarkBundle

    n = 8
    customers = pd.DataFrame(
        {
            "msno": [f"u{i}" for i in range(n)],
            "acquisition_month_label": ["2015-11"] * 4 + ["2015-12"] * 4,
            "observable_plan_days": [30, 30, 90, np.nan, 30, 7, 30, 30],
            "observable_plan_ambiguous": [False, False, False, True, False, False, False, False],
            "observable_is_auto_renew": [1.0, 0.0, np.nan, 1.0, 1.0, 0.0, 1.0, 1.0],
            "remaining_entitlement_days": [0, 10, 60, 200, np.nan, 5, 40, 0],
            "structured_comparator_eligible": [True, True, False, False, True, False, True, True],
            "residual_duration_days": [5] * n,
            "event_indicator": [1, 0, 1, 0, 0, 1, 0, 1],
        }
    )
    Y = np.ones((n, 6))
    bundle = LandmarkBundle(
        landmark_days=30,
        residual_max=5,
        customers=customers,
        Y=Y,
        survival={"km": Y.copy(), "temporal": Y.copy(), "full": Y.copy()},
        hazards={"temporal": np.zeros((n, 6)), "full": np.zeros((n, 6))},
        km_curve=np.ones(6),
        models={},
        feature_names={},
    )
    labels = assign_subgroup_labels(bundle)
    assert "unknown_or_ambiguous" in set(labels["plan_duration"])
    assert "unknown" in set(labels["auto_renew"])
    assert "r_gt_D" in set(labels["entitlement_timing"])
    assert "structured_eligible" in set(labels["structured_comparator"])
