"""Tests for M4.D2 survival-conditioned monetary prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from customer_intelligence.m4.conditional_gbr import marginalize_s2a, marginalize_s2b
from customer_intelligence.m4.d1_addendum import expiration_sse_contributions
from customer_intelligence.m4.m3_alignment_verify import demonstrate_summary_only_sort_failure
from customer_intelligence.m4.scenarios import (
    assign_binary_Z,
    assign_interval_k,
    s2a_weights_from_S,
    s2b_weights_from_S,
    verify_s2b_weights,
)


def test_binary_and_interval_labeling_boundaries():
    # Day-zero churn
    assert assign_binary_Z(1, 0, 120) == 0
    assert assign_interval_k(1, 0, 30) == 1
    # Boundary inclusive
    assert assign_interval_k(1, 30, 30) == 1
    assert assign_interval_k(1, 31, 30) == 2
    assert assign_interval_k(1, 120, 30) == 4
    assert assign_interval_k(1, 121, 30) == 5
    # Survived beyond H150 (event-free)
    assert assign_binary_Z(0, 120, 120) == 1
    assert assign_interval_k(0, 90, 60) == 4
    # Censored duration == D is NOT an observed churn when event_indicator=0
    assert assign_binary_Z(0, 120, 120) == 1


def test_s2b_telescoping_weights():
    S = np.linspace(1.0, 0.4, 121)
    pi = s2b_weights_from_S(S, 30)
    chk = verify_s2b_weights(pi, S, 30)
    assert chk["ok"]
    p0, p1 = s2a_weights_from_S(S, 120)
    assert abs(p1 - S[120]) < 1e-12
    assert abs(p0 + p1 - 1.0) < 1e-12
    assert abs(pi[-1] - p1) < 1e-12


def test_s2a_sensitivity_identity():
    m0 = np.array([10.0, 20.0, 0.0])
    m1 = np.array([40.0, 25.0, 5.0])
    s_f = np.array([0.8, 0.5, 0.2])
    s_t = np.array([0.7, 0.4, 0.3])
    y_f = s_f * m1 + (1 - s_f) * m0
    y_t = s_t * m1 + (1 - s_t) * m0
    assert np.allclose(y_f - y_t, (s_f - s_t) * (m1 - m0))


def test_summary_only_permutation_failure_synthetic():
    out = demonstrate_summary_only_sort_failure()
    assert out["endpoint_only_check_insufficient"]
    assert out["interior_max_abs_under_summary_only_sort"] > 0
    assert out["correct_reorder_interior_max_abs"] == 0.0


def test_expiration_sse_shares():
    df = pd.DataFrame(
        {
            "r": [0, 0, 10, 20],
            "y_early": [100.0, 100.0, 50.0, 50.0],
            "prediction_scored": [200.0, 0.0, 50.0, 100.0],
        }
    )
    out = expiration_sse_contributions(df)
    assert out["n_total"] == 4
    assert abs(out["r_eq_0"]["sse"] + out["r_gt_0"]["sse"] - out["total_sse"]) < 1e-9


def test_hybrid_mse_identity_toy():
    # n_F=4, n_R=2
    y = np.array([1.0, 2.0, 3.0, 4.0])
    d2 = np.array([1.5, 2.5, 3.5, 4.5])
    s2 = np.array([1.0, 2.0])  # on R positions 0,1
    in_r = np.array([True, True, False, False])
    hy = d2.copy()
    hy[in_r] = s2
    mse_d2_f = np.mean((d2 - y) ** 2)
    mse_hy = np.mean((hy - y) ** 2)
    mse_d2_r = np.mean((d2[in_r] - y[in_r]) ** 2)
    mse_s2_r = np.mean((s2 - y[in_r]) ** 2)
    lhs = mse_d2_f - mse_hy
    rhs = (in_r.sum() / len(y)) * (mse_d2_r - mse_s2_r)
    assert abs(lhs - rhs) < 1e-12


def test_operational_inference_ignores_outcome_permutation():
    """Marginalization depends only on PIT features + survival weights."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    from customer_intelligence.m4.features import GB_PREDICTOR_NAMES
    from customer_intelligence.m4.preprocess_gb import GBPreprocessor
    from customer_intelligence.m4.features import (
        BOOLEAN_FEATURES,
        CATEGORICAL_FEATURES,
        NUMERIC_FEATURES,
        TERNARY_FEATURES,
    )

    rng = np.random.default_rng(0)
    n = 40
    base = {c: rng.normal(size=n) for c in NUMERIC_FEATURES}
    for c in CATEGORICAL_FEATURES + BOOLEAN_FEATURES + TERNARY_FEATURES:
        base[c] = rng.integers(0, 2, size=n)
    df = pd.DataFrame(base)
    df["landmark_days"] = 30
    df["scenario_Z"] = rng.integers(0, 2, size=n)
    df["remaining_payments_ntd"] = rng.normal(100, 10, size=n)
    prep = GBPreprocessor(
        numeric_cols=list(NUMERIC_FEATURES),
        categorical_cols=list(CATEGORICAL_FEATURES)
        + list(BOOLEAN_FEATURES)
        + list(TERNARY_FEATURES)
        + ["scenario_Z"],
        predictor_names=list(GB_PREDICTOR_NAMES) + ["scenario_Z"],
        max_bins=255,
    )
    X, _ = prep.fit(df).transform(df)
    model = HistGradientBoostingRegressor(
        max_iter=20, max_leaf_nodes=7, min_samples_leaf=5, random_state=0, categorical_features=prep.categorical_feature_indices_
    )
    model.fit(X, df["remaining_payments_ntd"].to_numpy())
    S = np.clip(np.linspace(0.9, 0.5, 121)[None, :] + rng.normal(0, 0.01, size=(n, 121)), 0, 1)
    # enforce nonincreasing roughly
    S = np.maximum.accumulate(S[:, ::-1], axis=1)[:, ::-1]
    out1 = marginalize_s2a(model, prep, df.drop(columns=["scenario_Z"]), S)
    df2 = df.copy()
    df2["remaining_payments_ntd"] = rng.permutation(df2["remaining_payments_ntd"].to_numpy())
    out2 = marginalize_s2a(model, prep, df2.drop(columns=["scenario_Z"]), S)
    assert np.allclose(out1["yhat"], out2["yhat"])
