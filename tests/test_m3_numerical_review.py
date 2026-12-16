"""Synthetic tests for numerical review objective and reparameterization."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from customer_intelligence.m3_numerical_review.objective import (
    evaluate_objective,
    reparameterize_absorb_r_known,
    sigmoid,
)
from customer_intelligence.m3_numerical_review.reference_fit import fit_lbfgs_reference


def test_sigmoid_bounds():
    z = np.array([-100.0, 0.0, 100.0])
    p = sigmoid(z)
    assert p.min() >= 0 and p.max() <= 1
    assert p[1] == pytest.approx(0.5)


def test_reparameterize_r_known_preserves_logits():
    # X: intercept + r_known(=1) + one feature
    X = sparse.csr_matrix(np.array([[1.0, 0.5], [1.0, -0.2], [1.0, 1.0]]))
    names = ["r_known", "x1"]
    w = np.array([2.0, 0.3])
    b = -1.5
    w2, b2, _ = reparameterize_absorb_r_known(w, b, names)
    z1 = np.asarray(X @ w).ravel() + b
    z2 = np.asarray(X @ w2).ravel() + b2
    assert np.max(np.abs(z1 - z2)) < 1e-12
    assert w2[0] == 0.0
    assert b2 == pytest.approx(b + 2.0)


def test_objective_gradient_finite_difference():
    rng = np.random.default_rng(0)
    n, p = 200, 5
    X = sparse.csr_matrix(rng.normal(size=(n, p)))
    y = (rng.random(n) < 0.2).astype(float)
    w = rng.normal(size=p) * 0.1
    b = -2.0
    C = 0.5
    base = evaluate_objective(X, y, coef=w, intercept=b, C=C, batch_rows=100)
    # perturb intercept
    eps = 1e-5
    up = evaluate_objective(X, y, coef=w, intercept=b + eps, C=C, batch_rows=100)
    dn = evaluate_objective(X, y, coef=w, intercept=b - eps, C=C, batch_rows=100)
    fd = (up["objective_sum"] - dn["objective_sum"]) / (2 * eps)
    assert fd == pytest.approx(base["intercept_gradient_sum"], rel=1e-3, abs=1e-3)


def test_lbfgs_reduces_objective_from_bad_init():
    rng = np.random.default_rng(1)
    n, p = 300, 4
    X = sparse.csr_matrix(rng.normal(size=(n, p)))
    # make first column constant ones (like r_known)
    X = sparse.hstack([sparse.csr_matrix(np.ones((n, 1))), X], format="csr")
    y = (rng.random(n) < 0.15).astype(float)
    w0 = np.array([3.0, 0.1, -0.2, 0.05, 0.0])  # nonzero constant-col coef
    b0 = -1.0
    C = 1.0
    before = evaluate_objective(X, y, coef=w0, intercept=b0, C=C)
    ref = fit_lbfgs_reference(X, y, C=C, w0=w0, b0=b0, maxiter=80, gtol=1e-8)
    assert ref["diagnostics"]["objective_sum"] <= before["objective_sum"] + 1e-8
    # Constant column coef should move toward ~0 relative to magnitude of start
    assert abs(ref["coef"][0]) < abs(w0[0])
