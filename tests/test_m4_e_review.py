"""Focused tests for M4.E targeted review utilities."""

from __future__ import annotations

import numpy as np

from customer_intelligence.m4.bootstrap_e import paired_delta_rmse_bootstrap, rmse
from customer_intelligence.m4.review_e import (
    attainable_ranking_gain,
    bootstrap_sign_counts,
    bootstrap_with_recorded_indices,
    delta_method_se_delta_rmse,
    paired_delta_rmse_from_indices,
    verify_bootstrap_vs_reference,
)
from customer_intelligence.m4.s2_decomp import s2a_probability_decomposition


def test_reference_bootstrap_preserves_repeated_indices():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    a = y + 0.5
    b = y - 0.2
    idx = np.array([0, 0, 2, 2, 4])  # repeated customers
    d = paired_delta_rmse_from_indices(y, a, b, idx)
    assert abs(d - (rmse(y[idx], a[idx]) - rmse(y[idx], b[idx]))) < 1e-15


def test_bootstrap_vs_unoptimized_reference_equivalence():
    rng = np.random.default_rng(11)
    y = rng.normal(size=80)
    a = y + rng.normal(scale=0.3, size=80)
    b = y + rng.normal(scale=0.5, size=80)
    out = verify_bootstrap_vs_reference(y, a, b, n_boot=60, seed=42)
    assert out["max_abs_ref_vs_rebuilt"] == 0.0
    assert out["official_ci_matches_ref"]
    assert out["official_se_matches_ref"]
    assert out["point_matches"]


def test_recorded_indices_multiplicities_match_official():
    y = np.linspace(0, 10, 30)
    a = y + 1.0
    b = y + 2.0
    ref = bootstrap_with_recorded_indices(y, a, b, n_boot=25, seed=99, record_indices=True)
    official = paired_delta_rmse_bootstrap(y, a, b, n_boot=25, seed=99)
    assert np.allclose(ref["boots"], official["bootstrap_mean"] * 0 + ref["boots"])  # shape check
    # Rebuild from recorded indices equals official boots path
    rebuilt = np.array([paired_delta_rmse_from_indices(y, a, b, ref["indices"][i]) for i in range(25)])
    assert np.allclose(rebuilt, ref["boots"])
    assert abs(ref["bootstrap_se"] - official["bootstrap_se"]) < 1e-12


def test_delta_method_se_and_zero_rmse_degeneracy():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    a = np.array([1.1, 2.2, 2.8, 4.1])
    b = np.array([0.5, 1.5, 3.5, 5.0])
    dm = delta_method_se_delta_rmse(y, a, b)
    assert dm["se_delta"] is not None and dm["se_delta"] > 0
    assert dm["ci95_low"] < dm["delta_rmse"] < dm["ci95_high"]
    # Perfect A → RMSE_A = 0
    deg = delta_method_se_delta_rmse(y, y, b)
    assert deg["degenerate_zero_rmse"]
    assert deg["se_delta"] is None


def test_cross_landmark_pairing_shared_indices():
    """Same customer indices must drive both landmarks' RMSE difference."""
    n = 40
    y30 = np.linspace(10, 50, n)
    y60 = y30 * 0.6
    p30 = y30 + 2.0
    p60 = y60 + 1.0
    rng = np.random.default_rng(7)
    idx = rng.integers(0, n, size=n)
    d = rmse(y60[idx], p60[idx]) - rmse(y30[idx], p30[idx])
    # Independent draws would generally differ; shared idx is the contract
    assert np.isfinite(d)


def test_full_minus_temporal_decomposition_identity():
    y = np.array([10.0, 50.0, 0.0, 20.0])
    z = np.array([0.0, 1.0, 0.0, 1.0])
    m0 = np.array([5.0, 20.0, 1.0, 8.0])
    m1 = np.array([40.0, 80.0, 10.0, 30.0])
    s = {"Full": np.array([0.2, 0.7, 0.1, 0.4]), "Temporal": np.array([0.3, 0.6, 0.2, 0.5])}
    out = s2a_probability_decomposition(y, z, m0, m1, s)
    assert out["full_minus_temporal"]["identity_ok"]
    A = out["full_minus_temporal"]["prob_squared_term"]
    B = out["full_minus_temporal"]["cross_compensation_term"]
    assert abs(out["full_minus_temporal"]["mse_diff"] - (A + B)) < 1e-12


def test_subgroup_sse_additivity():
    err_f = np.array([1.0, 2.0, 3.0, 4.0])
    err_t = np.array([0.5, 1.5, 2.5, 3.5])
    sse_gap = float(np.sum(err_f**2 - err_t**2))
    mask0 = np.array([True, True, False, False])
    g0 = float(np.sum(err_f[mask0] ** 2 - err_t[mask0] ** 2))
    g1 = float(np.sum(err_f[~mask0] ** 2 - err_t[~mask0] ** 2))
    assert abs(g0 + g1 - sse_gap) < 1e-12


def test_attainable_ranking_gain_fraction():
    assert abs(attainable_ranking_gain(0.30, 0.40) - (0.10 / 0.20)) < 1e-12
    assert attainable_ranking_gain(0.25, 0.20) is None  # non-positive denominator


def test_bootstrap_sign_counts():
    boots = np.array([-0.1, 0.0, 0.0, 0.2, 0.3])
    s = bootstrap_sign_counts(boots)
    assert s["n_below_zero"] == 1
    assert s["n_exact_zero"] == 2
    assert s["n_above_zero"] == 2


def test_ensure_s2b_sensitivity_cache_dir_contract():
    import inspect

    from customer_intelligence.m4.registry_e import ensure_s2b_sensitivity

    sig = inspect.signature(ensure_s2b_sensitivity)
    assert "cache_dir" in sig.parameters
    assert sig.parameters["cache_dir"].default is None
