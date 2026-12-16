"""Tests for M4.E integrated evaluation helpers."""

from __future__ import annotations

import numpy as np

from customer_intelligence.m4.bootstrap_e import paired_delta_rmse_bootstrap, rmse
from customer_intelligence.m4.calibration_e import monetary_equal_mass_calibration
from customer_intelligence.m4.ranking_e import perfect_ranking_capture, value_capture_at_fraction
from customer_intelligence.m4.s2_decomp import s2a_probability_decomposition, weighted_brier


def test_paired_bootstrap_deterministic_and_delta_definition():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    a = np.array([1.1, 2.2, 2.5, 4.5])
    b = np.array([0.0, 0.0, 0.0, 0.0])
    point = rmse(y, a) - rmse(y, b)
    r1 = paired_delta_rmse_bootstrap(y, a, b, n_boot=200, seed=7)
    r2 = paired_delta_rmse_bootstrap(y, a, b, n_boot=200, seed=7)
    assert abs(r1["delta_rmse_point"] - point) < 1e-12
    assert r1["ci95_low"] == r2["ci95_low"]
    assert r1["ci95_high"] == r2["ci95_high"]


def test_value_capture_fractional_ties_and_constant_pred():
    y = np.array([10.0, 0.0, 0.0, 0.0])
    # All tied predictions → fractional allocation of 20% budget across all
    pred = np.ones(4)
    out = value_capture_at_fraction(y, pred, fraction=0.2, ids=np.arange(4))
    # 0.2 of each customer's Y: 0.2*10 / 10 = 0.2
    assert abs(out["capture"] - 0.2) < 1e-12
    # Perfect ranking: budget 0.8 of top customer with Y=10 → capture 0.8
    perf = perfect_ranking_capture(y, 0.2, ids=np.arange(4))
    assert abs(perf["capture"] - 0.8) < 1e-12


def test_calibration_preserves_tied_atoms():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    pred = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 9.0])  # tied atoms
    cal = monetary_equal_mass_calibration(y, pred, n_groups=3)
    # No group should split the first tied atom of three 1.0s incorrectly across groups
    # with atom integrity: first group must include all three 1.0 predictions or none
    for g in cal["groups"]:
        if g["min_pred"] == 1.0:
            assert g["max_pred"] == 1.0
            assert g["n"] == 3


def test_s2a_decomposition_identity():
    y = np.array([10.0, 50.0, 0.0])
    z = np.array([0.0, 1.0, 0.0])
    m0 = np.array([5.0, 20.0, 1.0])
    m1 = np.array([40.0, 80.0, 10.0])
    s = {"Full": np.array([0.2, 0.7, 0.1]), "Temporal": np.array([0.3, 0.6, 0.2])}
    out = s2a_probability_decomposition(y, z, m0, m1, s)
    assert out["sources"]["Full"]["mse_identity_ok"]
    assert out["full_minus_temporal"]["identity_ok"]
    wb = weighted_brier(s["Full"], z, m1 - m0)
    assert wb["weighted_brier"] is not None
    assert not wb["denominator_zero"]


def test_hybrid_mse_identity_still_holds_toy():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    d2 = np.array([1.5, 2.5, 3.5, 4.5])
    s2 = np.array([1.0, 2.0])
    in_r = np.array([True, True, False, False])
    hy = d2.copy()
    hy[in_r] = s2
    lhs = np.mean((d2 - y) ** 2) - np.mean((hy - y) ** 2)
    rhs = (in_r.sum() / len(y)) * (
        np.mean((d2[in_r] - y[in_r]) ** 2) - np.mean((s2 - y[in_r]) ** 2)
    )
    assert abs(lhs - rhs) < 1e-12
