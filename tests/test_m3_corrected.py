"""Tests for corrected M3 optimization parameterization and objective."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from customer_intelligence.m3_corrected.design_reduce import reduce_design
from customer_intelligence.m3_corrected.optimize import check_acceptance, fit_candidate_lbfgs
from customer_intelligence.m3_corrected.tied_patterns import compare_fixed_feature_patterns
from customer_intelligence.m3_numerical_review.objective import evaluate_objective, sigmoid
from customer_intelligence.m3b.models import select_by_mean_daily_brier


def test_reduce_drops_all_ones_and_zeros():
    X = sparse.csr_matrix(
        np.array(
            [
                [1.0, 0.0, 2.0, 0.0],
                [1.0, 0.0, -1.0, 0.0],
                [1.0, 0.0, 0.5, 0.0],
            ]
        )
    )
    y = np.array([0.0, 1.0, 0.0])
    names = ["r_known", "zero_col", "x", "also_zero"]
    red = reduce_design(X, y, names, drop_all_ones=True, drop_all_zeros=True)
    assert red.feature_names_red == ["x"]
    assert {d["name"] for d in red.dropped} == {"r_known", "zero_col", "also_zero"}
    w_full = red.expand_coef(np.array([0.3]))
    assert w_full.tolist() == [0.0, 0.0, 0.3, 0.0]


def test_all_ones_column_optimum_is_zero_coef():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=(n, 2))
    X = sparse.csr_matrix(np.column_stack([np.ones(n), x]))
    y = (rng.random(n) < sigmoid(x @ np.array([0.5, -0.2]) - 1.0)).astype(float)
    names = ["r_known", "x1", "x2"]
    red = reduce_design(X, y, names)
    fit = fit_candidate_lbfgs(
        red, C=1.0, w0_full=None, b0=0.0, maxiter=200, gtol=1e-8, ftol=1e-14, batch_rows=200
    )
    assert abs(fit["coef_full"][0]) < 1e-3
    acc = check_acceptance(
        fit,
        {
            "max_abs_intercept_grad_over_events": 0.01,
            "max_feature_grad_inf_norm": 0.05,
            "max_abs_r_known_coef": 1e-3,
        },
    )
    assert acc["r_known_ok"]


def test_redundant_entitlement_indicators_finite_optimum():
    rng = np.random.default_rng(4)
    n = 300
    before = (rng.random(n) < 0.4).astype(float)
    equals = (rng.random(n) < 0.3).astype(float)
    # force partition of r_known=1
    after = 1.0 - before
    # make mutually exclusive-ish: reset overlaps
    equals = equals * (1 - before)
    after = 1.0 - before - equals
    r_known = before + equals + after
    assert np.allclose(r_known, 1.0)
    x = rng.normal(size=n)
    X = sparse.csr_matrix(np.column_stack([r_known, before, equals, after, x]))
    y = (rng.random(n) < sigmoid(0.4 * x - 1.2)).astype(float)
    names = ["r_known", "before", "equals", "after", "x"]
    red = reduce_design(X, y, names)
    fit = fit_candidate_lbfgs(
        red, C=0.5, w0_full=None, b0=0.0, maxiter=300, gtol=1e-8, ftol=1e-14, batch_rows=150
    )
    assert np.isfinite(fit["diagnostics_full"]["objective_sum"])
    assert abs(fit["coef_full"][0]) < 1e-3


def test_sparse_dense_objective_agreement():
    rng = np.random.default_rng(1)
    Xd = rng.normal(size=(100, 4))
    Xs = sparse.csr_matrix(Xd)
    y = (rng.random(100) < 0.2).astype(float)
    w = rng.normal(size=4) * 0.1
    b = -1.0
    a = evaluate_objective(Xs, y, coef=w, intercept=b, C=0.5, batch_rows=40)
    bobj = evaluate_objective(sparse.csr_matrix(Xd), y, coef=w, intercept=b, C=0.5, batch_rows=1000)
    assert a["objective_sum"] == pytest.approx(bobj["objective_sum"], rel=1e-12)


def test_summed_vs_avg_objective_scaling():
    rng = np.random.default_rng(2)
    X = sparse.csr_matrix(rng.normal(size=(50, 3)))
    y = (rng.random(50) < 0.25).astype(float)
    w = rng.normal(size=3) * 0.05
    b = -0.5
    C = 0.2
    d = evaluate_objective(X, y, coef=w, intercept=b, C=C)
    assert d["objective_avg_sklearn"] == pytest.approx(d["objective_sum"] / 50, rel=1e-12)
    assert d["l2_penalty_avg"] == pytest.approx(d["l2_penalty_sum"] / 50, rel=1e-12)


def test_l2_penalty_scales_with_C():
    rng = np.random.default_rng(3)
    X = sparse.csr_matrix(rng.normal(size=(80, 3)))
    y = (rng.random(80) < 0.2).astype(float)
    w = rng.normal(size=3)
    b = -0.8
    j1 = evaluate_objective(X, y, coef=w, intercept=b, C=0.1)
    j2 = evaluate_objective(X, y, coef=w, intercept=b, C=1.0)
    assert j1["l2_penalty_sum"] == pytest.approx(10.0 * j2["l2_penalty_sum"], rel=1e-12)
    assert j1["nll_sum"] == pytest.approx(j2["nll_sum"], rel=1e-12)


def test_gradient_finite_difference_features():
    rng = np.random.default_rng(5)
    n, p = 120, 4
    X = sparse.csr_matrix(rng.normal(size=(n, p)))
    y = (rng.random(n) < 0.25).astype(float)
    w = rng.normal(size=p) * 0.05
    b = -1.0
    C = 0.4
    base = evaluate_objective(X, y, coef=w, intercept=b, C=C)
    eps = 1e-6
    for j in range(p):
        wp = w.copy()
        wm = w.copy()
        wp[j] += eps
        wm[j] -= eps
        up = evaluate_objective(X, y, coef=wp, intercept=b, C=C)
        dn = evaluate_objective(X, y, coef=wm, intercept=b, C=C)
        fd = (up["objective_sum"] - dn["objective_sum"]) / (2 * eps)
        assert fd == pytest.approx(base["feature_grad_sum"][j], rel=2e-3, abs=2e-3)


def test_lbfgs_matches_sklearn_lbfgs_small():
    rng = np.random.default_rng(6)
    n, p = 250, 5
    Xd = rng.normal(size=(n, p))
    y = (rng.random(n) < sigmoid(Xd @ np.array([0.4, -0.3, 0.1, 0.0, -0.2]) - 0.8)).astype(float)
    X = sparse.csr_matrix(Xd)
    names = [f"x{i}" for i in range(p)]
    red = reduce_design(X, y, names, drop_all_ones=False, drop_all_zeros=False)
    C = 0.5
    fit = fit_candidate_lbfgs(
        red, C=C, w0_full=None, b0=0.0, maxiter=500, gtol=1e-8, ftol=1e-14, batch_rows=250
    )
    sk = LogisticRegression(
        C=C,
        solver="lbfgs",
        fit_intercept=True,
        max_iter=2000,
        tol=1e-10,
        random_state=0,
    )
    sk.fit(Xd, y)
    # Compare probabilities rather than exact coefs (identifiability / scaling)
    p_ours = 1.0 / (1.0 + np.exp(-(Xd @ fit["coef_full"] + fit["intercept"])))
    p_sk = sk.predict_proba(Xd)[:, 1]
    assert np.max(np.abs(p_ours - p_sk)) < 5e-3


def test_intercept_only_balances_events():
    rng = np.random.default_rng(7)
    n = 500
    X = sparse.csr_matrix(np.zeros((n, 1)))
    y = (rng.random(n) < 0.2).astype(float)
    names = ["zero"]
    red = reduce_design(X, y, names, drop_all_ones=False, drop_all_zeros=True)
    fit = fit_candidate_lbfgs(
        red, C=1.0, w0_full=None, b0=0.0, maxiter=100, gtol=1e-10, ftol=1e-14, batch_rows=500
    )
    p = sigmoid(np.full(n, fit["intercept"]))
    assert abs(p.sum() - y.sum()) / max(y.sum(), 1.0) < 1e-6


def test_selection_prefers_stronger_C_on_tie():
    cands = [
        {"C": 1.0, "mean_daily_brier": 0.1, "converged": True},
        {"C": 0.01, "mean_daily_brier": 0.1, "converged": True},
    ]
    assert select_by_mean_daily_brier(cands)["C"] == 0.01


def test_tied_pattern_matcher_counts():
    import pandas as pd

    df = pd.DataFrame(
        {
            "remaining_entitlement_days": [1.0, 1.0, 2.0],
            "observable_plan_days": [30.0, 30.0, 30.0],
            "observable_plan_list_price": [99.0, 99.0, 99.0],
            "observable_is_auto_renew": [1.0, 1.0, 1.0],
            "observable_plan_ambiguous": [False, False, False],
            "cum_observed_payment_amount_ntd": [99, 99, 99],
            "n_observed_payments": [1, 1, 1],
            "n_observed_transactions": [1, 1, 1],
            "last_eligible_payment_amount_ntd": [99, 99, 99],
            "mean_eligible_payment_amount_ntd": [99.0, 99.0, 99.0],
            "days_since_last_payment": [30, 30, 30],
            "days_since_last_transaction": [30, 30, 30],
            "n_cancel_events_observed": [0, 0, 0],
            "n_renewal_like_events_observed": [0, 0, 0],
            "had_observable_plan_change": [False, False, False],
            "registration_to_acquisition_days": [0, 0, 0],
        }
    )
    y = np.array([1.0, 0.0, 1.0])
    so = np.array([0.5, 0.5, 0.7])
    sc = np.array([0.55, 0.55, 0.65])
    rows = compare_fixed_feature_patterns(
        df,
        y,
        so,
        sc,
        [
            {
                "label": "r1",
                "pattern": {"remaining_entitlement_days": "1.0", "observable_plan_days": "30.0"},
            }
        ],
    )
    assert rows[0]["n"] == 2
    assert rows[0]["observed_survival"] == pytest.approx(0.5)


def test_held_out_partition_name_in_config():
    from customer_intelligence.m3_corrected.config import load_m3_corrected_config

    cfg = load_m3_corrected_config()
    assert cfg.analysis["held_out_partition"] == "held_out"
    assert cfg.regularization_C == [0.001, 0.01, 0.1, 1.0]
